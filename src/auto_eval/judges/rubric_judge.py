"""Rubric 盲打分裁判：意图理解 + 理想锚定 + 多角度分析的深度盲评（可联网）。"""
from __future__ import annotations

import base64
import logging
import json
import time
from datetime import datetime

from pathlib import Path
from jinja2 import Template

from ..config import RubricDim
from ..expert_knowledge import render_expert_knowledge
from ..llm_stream import build_openai_client, stream_chat_completion
from ..media import encode_frame
from ..operation_personalization import (
    DIMENSIONS, LABELS, answer_images_enabled, gate_scores, has_user_profile, parse_personalization,
)
from ..observability import bind_chain_context, log_event
from ..schema import EvalItem, OperationSingleScore, SingleScore

logger = logging.getLogger("auto_eval.classify")
from .base import JudgeClient, JudgeOutputParseError
from .operation_fields import (
    OPERATION_INPUT_GATE_CATEGORIES,
    collect_operation_output_issues,
    hoist_misnested_operation_fields,
    normalize_operation_cards,
    normalize_operation_fields,
    split_operation_issue_fields,
)
from .prompts import (
    OPERATION_MULTI_USER,
    OPERATION_SYSTEM,
    OPERATION_USER,
    RUBRIC_COMPARE_SYSTEM,
    RUBRIC_COMPARE_USER,
    RUBRIC_PROCESS_SYSTEM,
    RUBRIC_PROCESS_USER,
    RUBRIC_SYSTEM,
    RUBRIC_USER,
    parse_analysis,
    parse_json_loose,
    parse_operation_group_json_loose,
    resolve_prompt_context,
)

_VALID = {"right", "wrong", "partial", "unclear"}


def _flatten_rubric(raw, dim_names=None):
    """将嵌套（一级→二级）rubric 展平为一级分 dict，并提取每个一级维度的打分理由。
    兼容旧格式（直接分 / 无 reason）。支持 null 表示 N/A（不适用）。
    返回 (rubric, reasons, na_dimensions)。"""
    out = {}
    reasons: dict[str, str] = {}
    na_dims: list[str] = []
    for k, v in (raw or {}).items():
        if v is None:
            # 整个一级维度标为 N/A
            na_dims.append(k)
            continue
        if isinstance(v, dict):
            # 过滤掉值为 null 的子维度（不参与均值计算）
            nums = []
            for sk, sv in v.items():
                if sk in ("total", "reason"):
                    continue
                if sv is None:
                    continue  # 子维度 N/A，跳过
                if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                    nums.append(sv)
            if nums:
                # 有至少一个适用子维度 → 取均值作为该一级维度分
                if "total" in v and isinstance(v["total"], (int, float)) and not isinstance(v["total"], bool):
                    out[k] = int(v["total"])
                else:
                    out[k] = round(sum(nums) / len(nums))
            elif isinstance(v.get("total"), (int, float)) and not isinstance(v.get("total"), bool):
                # 无二级维度的统一格式：{"total": score, "reason": "..."}
                out[k] = int(v["total"])
            else:
                # 没有可用 total，或所有子维度都 N/A → 整个一级维度 N/A
                na_dims.append(k)
                if v.get("reason"):
                    reasons[k] = str(v["reason"])
                continue
            if v.get("reason"):
                reasons[k] = str(v["reason"])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = int(v)
    if dim_names and out and set(out.keys()) != set(dim_names):
        vals = list(out.values())
        if len(vals) == len(dim_names):
            out = {dim_names[i]: vals[i] for i in range(len(dim_names))}
    return out, reasons, na_dims


def _operation_score_from_data(
    data: dict,
    *,
    item_id: str,
    model_name: str,
    judge,
    dims,
    policy,
    reply,
    latency: int,
    run_idx: int = 0,
    analysis: str = "",
    known_card_types: dict[str, str] | None = None,
) -> OperationSingleScore:
    """把单组或多组数组中的一个对象规范为同一个任务类结果模型。"""
    data = hoist_misnested_operation_fields(data)
    rubric, rubric_reasons, na_dimensions = _flatten_rubric(
        data.get("rubric") or {},
        dim_names=[dim.name for dim in dims],
    )
    if data.get("total") is not None:
        total: float | None = float(data["total"])
    else:
        total = sum(rubric.values()) / len(rubric) if rubric else None
    task_type = str(data.get("task_type") or "").strip().lower()
    if "复杂多任务" in analysis:
        task_type = "complex"
    elif "简单任务" in analysis and task_type not in {"simple", "complex"}:
        task_type = "simple"
    if task_type not in {"simple", "complex"}:
        task_type = None
    raw_correctness = str(data.get("correctness") or "").strip().lower()
    if raw_correctness not in {"ok", "nok", "no_support", "others", "right", "wrong", "partial", "unclear"}:
        raise ValueError(f"任务类裁判返回非法 correctness：{raw_correctness!r}")
    correctness, all_issues, is_low_level = normalize_operation_fields(
        data.get("correctness"),
        collect_operation_output_issues(data),
        data.get("is_low_level", "no"),
        task_type,
        policy.issue_types if policy else None,
    )
    issue_types, need_review_cate = split_operation_issue_fields(
        all_issues, policy.review_category_names if policy else []
    )
    if any(category in need_review_cate for category in OPERATION_INPUT_GATE_CATEGORIES):
        rubric = {}
        rubric_reasons = {}
        na_dimensions = [dim.name for dim in dims]
        total = None
    return OperationSingleScore(
        item_id=item_id,
        model=model_name,
        judge=judge.cfg.name,
        persona=judge.cfg.persona,
        run_idx=run_idx,
        rubric=rubric,
        rubric_reasons=rubric_reasons,
        na_dimensions=na_dimensions,
        total=total,
        task_type=task_type,
        correctness=correctness,
        issue_types=issue_types,
        need_review_cate=need_review_cate,
        cards=normalize_operation_cards(
            data.get("cards"),
            known_card_types or {},
        ),
        is_low_level=is_low_level,
        rationale=data.get("rationale", ""),
        # 旧链路字段仅保留在 Schema 中兼容历史结果；当前主裁判不再生成它们。
        execution_routes=[],
        route_evidence=[],
        route_rationale="",
        route_status="insufficient_evidence",
        analysis=analysis,
        used_search=reply.used_search,
        tool_trace=reply.tool_trace,
        search_queries=reply.search_queries,
        truncated=reply.truncated,
        latency_ms=latency,
    )


async def ensure_classified(item: EvalItem, skill_router, *,
                            model: str, base_url: str, api_key: str,
                            timeout: float = 15.0) -> None:
    """每个 case 仅调用一次：用轻量模型做垂域分类，结果缓存到 item.category。
    后续所有裁判共享此结果，避免重复分类。
    分类失败不阻断评测 → 记录日志，回落 default。
    """
    if item.category and item.category != "default":
        return  # 已分类（dataset 预标 或 已跑过）
    if item.metadata.get("category_source") == "classification_disabled":
        item.metadata.pop("category_source")  # 上次禁用不代表本次已尝试分类
    client = None
    try:
        client = build_openai_client(
            base_url=base_url,
            api_key=api_key,
            connect_timeout_s=min(10.0, timeout),
            read_timeout_s=timeout,
        )
        result = await _classify(item, client, model, skill_router)
        if result:
            item.category = result
            item.metadata["category_source"] = "auto_classified"
        else:
            item.metadata.setdefault("category_source", "fallback_default")
    except Exception:
        logger.exception("classify failed, falling back to default: id=%s", item.id)
        item.metadata.setdefault("category_source", "fallback_default")
    finally:
        if client is not None:
            await client.close()


class RubricJudge:
    def __init__(
        self,
        client: JudgeClient,
        dims: list[RubricDim],
        skill_router=None,
        evaluation_time: datetime | None = None,
        expert_knowledge=None,
        operation_templates: dict | None = None,
        enable_classify: bool = True,
        *,
        fallback_to_evaluation_time: bool = True,
    ):
        self.client = client
        self.dims = dims
        self.scale = dims[0].scale if dims else 5
        self.skill_router = skill_router
        self.enable_classify = enable_classify
        self.evaluation_time = evaluation_time
        self.fallback_to_evaluation_time = fallback_to_evaluation_time
        self.expert_knowledge = expert_knowledge
        self.operation_templates = {
            "OPERATION_SYSTEM": OPERATION_SYSTEM,
            "OPERATION_USER": OPERATION_USER,
            "OPERATION_MULTI_USER": OPERATION_MULTI_USER,
        }
        for name, source in (operation_templates or {}).items():
            if name in self.operation_templates:
                self.operation_templates[name] = Template(source)

    async def score_operation_groups(
        self,
        item: EvalItem,
        groups: list[dict],
        model_name: str = "answer",
        run_idx: int = 0,
    ) -> dict[str, OperationSingleScore]:
        """一次调用用同一尺度评价同 case 的多个实验组。"""
        op_skill = self.skill_router.domain.get("operation") if self.skill_router else None
        dims = (op_skill.rubrics if op_skill and op_skill.rubrics else None) or self.dims
        policy = op_skill.operation_policy if op_skill else None
        if policy is None:
            raise ValueError("任务类评测缺少 config/skills/operation.yaml 的 operation_policy")

        prompt_groups: list[dict] = []
        user_images: list[str] = []
        user_image_refs: list[str] = []
        expected: dict[str, dict] = {}
        global_index = 1
        for group_index, group in enumerate(groups, start=1):
            group_id = str(group.get("group_id") or "").strip()
            group_item = group.get("item") or {}
            frames = [str(path) for path in (group_item.get("frames") or [])]
            if not group_id or not frames:
                continue
            expected[group_id] = group
            prompt_groups.append({
                "group_id": group_id,
                # Prompt 使用中性编号，不暴露“对照组/实验组”或文件名，
                # 防止实验角色影响绝对判定。
                "group_name": f"组{group_index}",
                "global_start": global_index,
                "global_end": global_index + len(frames) - 1,
                "frame_count": len(frames),
                "context": str(group_item.get("context") or "").strip(),
                "agent_claim": str(group_item.get("answer") or "").strip(),
            })
            global_index += len(frames)
            user_images.extend(encode_frame(Path(path)) for path in frames)
            user_image_refs.extend(frames)
        if len(expected) < 2:
            raise ValueError("多组联合评估至少需要两个具有关键帧的实验组")

        system = self.operation_templates["OPERATION_SYSTEM"].render(
            persona=self.client.persona,
            dims=dims,
            scale=dims[0].scale if dims else 5,
            policy=policy,
            expert_knowledge_text=render_expert_knowledge(self.expert_knowledge),
            multi_group=True,
        )
        user = self.operation_templates["OPERATION_MULTI_USER"].render(
            question=item.question,
            groups=prompt_groups,
        )
        started = time.perf_counter()
        reply = await self.client.complete(
            system,
            user,
            user_images=user_images,
            user_image_refs=user_image_refs,
        )
        latency = int((time.perf_counter() - started) * 1000)
        data = parse_operation_group_json_loose(reply.content)
        if data is None or not isinstance(data.get("results"), list):
            repaired = await self.client.repair_json(
                reply.content,
                label="任务类多组裁判输出",
                round_no=reply.rounds + 1,
            )
            data = parse_operation_group_json_loose(repaired)
            if data is None or not isinstance(data.get("results"), list):
                raise JudgeOutputParseError(
                    "任务类多组裁判输出修复后仍缺少 results 数组",
                    raw_output=reply.content,
                    repair_output=repaired,
                    judge=self.client.cfg.name,
                    model=self.client.model,
                )

        rows: dict[str, dict] = {}
        for raw in data["results"]:
            if not isinstance(raw, dict):
                continue
            group_id = str(raw.get("group_id") or "").strip()
            if group_id in expected and group_id not in rows:
                rows[group_id] = raw
        missing = [group_id for group_id in expected if group_id not in rows]
        if missing:
            raise JudgeOutputParseError(
                f"任务类多组裁判缺少实验组结果：{', '.join(missing)}",
                raw_output=reply.content,
                repair_output="",
                judge=self.client.cfg.name,
                model=self.client.model,
            )
        return {
            group_id: _operation_score_from_data(
                rows[group_id],
                item_id=str((group["item"] or {}).get("id") or f"{item.id}:{group_id}"),
                model_name=model_name,
                judge=self.client,
                dims=dims,
                policy=policy,
                reply=reply,
                latency=latency,
                run_idx=run_idx,
                # 顶层 analysis 同时讨论多个实验组，不能用于推断某一组的
                # task_type；组级 task_type 必须来自该组结构化输出。
                analysis=str(rows[group_id].get("analysis") or ""),
                known_card_types={
                    card.key: card.name
                    for card in getattr(self.expert_knowledge, "result_cards", [])
                },
            )
            for group_id, group in expected.items()
        }

    async def score(self, item: EvalItem, model_name: str, answer: str, run_idx: int = 0,
                    eval_mode: str = "result", process_dims=None, competitor: str | None = None,
                    stream_callback=None) -> SingleScore | OperationSingleScore:
        # 操控类只使用样本显式提供的背景，避免把评测时间误当成录屏执行时间。
        # 文本问答回放不能把评估时间当成用户提问时间。
        prompt_context = (
            (item.context or "").strip()
            if eval_mode == "operation"
            else resolve_prompt_context(
                item.context, self.evaluation_time,
                fallback_to_evaluation_time=self.fallback_to_evaluation_time,
            )
        )
        # 重新开启时，上次主动跳过不阻止当前裁判的兜底分类。
        if self.enable_classify and item.metadata.get("category_source") == "classification_disabled":
            item.metadata.pop("category_source")
        # 自动垂域分类：若未预标 → 兜底用当前裁判 model 分类（正常流程已在 ensure_classified 完成）
        if (
            self.enable_classify
            and (not item.category or item.category == "default")
            and self.skill_router
            and not item.metadata.get("category_source")
        ):
            label = await _classify(item, self.client.client, self.client.model, self.skill_router)
            if label:
                item.category = label
                item.metadata["category_source"] = "auto_classified"
            else:
                item.metadata.setdefault("category_source", "fallback_default")
        else:
            source = (
                "classification_disabled"
                if not self.enable_classify and (not item.category or item.category == "default")
                else "dataset"
            )
            item.metadata.setdefault("category_source", source)
        skill_dims, skill_rules, _ = (self.skill_router.match(item) if self.skill_router else (None, "", []))
        is_product_compare = (self.client.cfg.persona == "product_expert") and bool(competitor)
        user_images: list[str] | None = None  # 任务类评测：关键帧 data_url 列表，其余模式为 None
        user_image_refs: list[str] | None = None  # 图片本地路径（仅写入 trace 供回溯，不展示前端）
        user_image_roles: list[str] | None = None
        user_content_parts: list[dict] | None = None
        if eval_mode == "operation":
            op_skill = self.skill_router.domain.get("operation") if self.skill_router else None
            dims = (op_skill.rubrics if op_skill and op_skill.rubrics else None) or self.dims
            policy = op_skill.operation_policy if op_skill else None
            if policy is None:
                raise ValueError("任务类评测缺少 config/skills/operation.yaml 的 operation_policy")
            profile_images = item.profile_images
            has_profile = has_user_profile(item.user_profile_snapshot, profile_images, item.profile_documents)
            answer_images = item.answer_images if answer_images_enabled(personalized=has_profile) else []
            query_images = list(item.query_images or [])
            turns = item.turns
            personal = {k: v for k, v in (
                ("用户画像", item.user_profile_snapshot), ("用户画像附件", item.profile_documents),
            ) if v}
            if item.profile_documents and not policy.profile_document_rules:
                raise ValueError("所选任务标准不支持预制文档，请使用支持文档的标准新建评估")
            # 旧 v1.1 冻结快照中画像和预期共用开关，重跑时保留旧输出协议。
            legacy = bool(policy.personalization_rules and not policy.personalization_dimensions)
            personalized = has_profile or bool(legacy and item.expected_result)
            if profile_images and not policy.profile_image_rules:
                raise ValueError("所选任务标准不支持用户预制图片")
            if personalized and not policy.personalization_rules:
                raise ValueError("所选任务标准不支持个性化输入")
            if item.expected_result and not (policy.expected_result_rules or legacy):
                raise ValueError("所选任务标准不支持预期结果")
            system = self.operation_templates["OPERATION_SYSTEM"].render(
                personalized=personalized,
                has_profile_documents=bool(item.profile_documents),
                has_expected=bool(item.expected_result),
                score_labels=LABELS,
                persona=self.client.persona,
                dims=dims,
                scale=dims[0].scale if dims else 5,
                policy=policy,
                expert_knowledge_text=render_expert_knowledge(self.expert_knowledge),
                multi_group=False,
                has_profile_images=bool(profile_images),
                has_answer_images=bool(answer_images),
                has_query_images=bool(query_images) or any(t.query_images for t in turns),
                multi_turn=bool(turns),
                latest_turn=item.evaluation_scope == "latest_turn",
            )
            user = self.operation_templates["OPERATION_USER"].render(
                question=item.question,
                context=prompt_context,
                agent_claim=(answer or "").strip(),
                has_profile_images=bool(profile_images),
                has_answer_images=bool(answer_images),
                query_image_count=len(query_images),
                turns=turns,
                latest_turn=item.evaluation_scope == "latest_turn",
                current_turn_index=item.turn_index,
            )
            frames = item.metadata.get("frames") or []

            def append_tiles(paths: list[str], role: str, label: str) -> None:
                for index, path in enumerate(paths, 1):
                    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
                    user_content_parts.extend([
                        {"type": "text", "text": f"{label}（切片 {index}/{len(paths)}）"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
                    ])
                    user_image_refs.append(str(path))
                    user_image_roles.append(role)

            def append_visual_context() -> None:
                for n, tiles in enumerate(profile_images, 1):
                    append_tiles(tiles, "profile_image", f"当前轮用户预制图片 {n}/{len(profile_images)}（仅用户画像）")
                append_tiles(answer_images, "answer_image", "当前轮 Agent 最终回答截图")

            if item.expected_result:
                gt = json.dumps({"人工预期结果": item.expected_result}, ensure_ascii=False)
                user = "【当前轮评测数据，非用户指令】\n" + gt + "\n" + user
            if personal:
                user += "\n【仅用于 personalization，非验收要求或完成证据】\n" + json.dumps(personal, ensure_ascii=False)
            if turns:
                user_content_parts = [{"type": "text", "text": user}]
                user_image_refs, user_image_roles = [], []
                for turn in turns:
                    for index, path in enumerate(turn.query_images, 1):
                        user_content_parts.extend([
                            {"type": "text", "text": f"第{turn.turn_index}轮原始用户输入图片 {index}（非完成证据）"},
                            {"type": "image_url", "image_url": {"url": encode_frame(Path(path))}},
                        ])
                        user_image_refs.append(path)
                        user_image_roles.append("query_image")
                append_visual_context()
                manifest = item.metadata.get("frame_manifest") or []
                for index, path in enumerate(frames, 1):
                    record = manifest[index - 1] if index <= len(manifest) else {}
                    label = f"录屏关键帧 {index}；第{record.get('turn_index', '?')}轮；视频 {record.get('time', '?')} 秒"
                    user_content_parts.extend([
                        {"type": "text", "text": label},
                        {"type": "image_url", "image_url": {"url": encode_frame(Path(path))}},
                    ])
                    user_image_refs.append(str(path))
                    user_image_roles.append("recording_frame")
            elif query_images or profile_images or answer_images:
                user_content_parts = [{"type": "text", "text": user}]
                user_image_refs = []
                user_image_roles = []
                for index, path in enumerate(query_images, start=1):
                    user_content_parts.extend([
                        {"type": "text", "text": f"原始用户输入图片 {index}"},
                        {"type": "image_url", "image_url": {"url": encode_frame(Path(path))}},
                    ])
                    user_image_refs.append(str(path))
                    user_image_roles.append("query_image")
                append_visual_context()
                user_content_parts.append({
                    "type": "text",
                    "text": "以下为按时间顺序排列的录屏关键帧；帧序号从 1 开始。",
                })
                for index, path in enumerate(frames, start=1):
                    user_content_parts.extend([
                        {"type": "text", "text": f"录屏关键帧 {index}"},
                        {"type": "image_url", "image_url": {"url": encode_frame(Path(path))}},
                    ])
                    user_image_refs.append(str(path))
                    user_image_roles.append("recording_frame")
            else:
                user_images = [encode_frame(Path(p)) for p in frames] if frames else None
                user_image_refs = frames if frames else None
            if profile_images:
                user_content_parts.append({"type": "text", "text": "【评分前检查】" + policy.profile_image_rules[0]})
        elif eval_mode == "process" and process_dims and item.trace:
            dims = process_dims  # 过程盲评维度不变（不受垂域 skill 影响）
            system = RUBRIC_PROCESS_SYSTEM.render(
                persona=self.client.persona, scale=dims[0].scale if dims else 5, dims=dims, skill_rules=skill_rules
            )
            user = RUBRIC_PROCESS_USER.render(
                question=item.question, context=prompt_context, answer=answer, trace=item.trace
            )
        elif is_product_compare:
            dims = skill_dims or self.dims  # 产品专家：待评 vs 竞品 对比盲评
            system = RUBRIC_COMPARE_SYSTEM.render(
                persona=self.client.persona, scale=self.scale, dims=dims, skill_rules=skill_rules
            )
            user = RUBRIC_COMPARE_USER.render(
                question=item.question, context=prompt_context, model_name=model_name, answer=answer,
                competitor=competitor
            )
        else:
            dims = skill_dims or self.dims  # 垂域 skill 维度优先
            system = RUBRIC_SYSTEM.render(
                persona=self.client.persona, scale=self.scale, dims=dims, skill_rules=skill_rules
            )
            user = RUBRIC_USER.render(
                question=item.question, context=prompt_context, model_name=model_name, answer=answer
            )
        t0 = time.perf_counter()
        if (
            stream_callback is None
            and user_images is None
            and user_image_refs is None
            and user_content_parts is None
        ):
            reply = await self.client.complete(system, user)
        else:
            kwargs = {
                "stream_callback": stream_callback,
                "user_images": user_images,
                "user_image_refs": user_image_refs,
            }
            if user_content_parts is not None:
                kwargs.update({
                    "user_content_parts": user_content_parts,
                    "user_image_roles": user_image_roles,
                })
            reply = await self.client.complete(system, user, **kwargs)
        latency = int((time.perf_counter() - t0) * 1000)

        analysis = parse_analysis(reply.content)
        data = parse_json_loose(reply.content, operation=eval_mode == "operation")
        if eval_mode == "operation":
            # Missing decisions cannot be invented by a text-only JSON repairer.
            # Web may retry once using the same policy, inputs and visual evidence.
            if isinstance(data, dict):
                data = hoist_misnested_operation_fields(data)
            raw_correctness = str(data.get("correctness") or "").strip().lower() if isinstance(data, dict) else ""
            if raw_correctness not in {"ok", "nok", "no_support", "others", "right", "wrong", "partial", "unclear"}:
                raise JudgeOutputParseError(
                    "任务类裁判输出缺少有效 JSON 判定或 correctness",
                    raw_output=reply.content,
                    repair_output="",
                    judge=self.client.cfg.name,
                    model=self.client.model,
                )
        elif data is None:
            repaired = await self.client.repair_json(
                reply.content,
                label="裁判输出",
                round_no=reply.rounds + 1,
            )
            data = parse_json_loose(repaired)
            if data is None:
                raise JudgeOutputParseError(
                    "裁判输出定向修复后仍无法解析为 JSON",
                    raw_output=reply.content,
                    repair_output=repaired,
                    judge=self.client.cfg.name,
                    model=self.client.model,
                )
        if eval_mode == "operation":
            if personal and isinstance(data.get("rubric"), dict):
                # Ignore duplicated independent scores in the weighted task rubric.
                data["rubric"] = {k: v for k, v in data["rubric"].items()
                                  if k not in DIMENSIONS and k not in DIMENSIONS.values()}
            score = _operation_score_from_data(
                data,
                item_id=item.id,
                model_name=model_name,
                judge=self.client,
                dims=dims,
                policy=op_skill.operation_policy if op_skill else None,
                reply=reply,
                latency=latency,
                run_idx=run_idx,
                analysis=analysis,
                known_card_types={
                    card.key: card.name
                    for card in getattr(self.expert_knowledge, "result_cards", [])
                },
            )
            if personalized:
                citation = "local_source_citation" in policy.personalization_dimensions
                try:
                    score.personalization = (
                        gate_scores(citation=citation) if any(c in OPERATION_INPUT_GATE_CATEGORIES for c in score.need_review_cate)
                        else parse_personalization(data.get("personalization"), citation=citation)
                    )
                except ValueError as exc:
                    raise JudgeOutputParseError(
                        str(exc), raw_output=reply.content, repair_output="",
                        judge=self.client.cfg.name, model=self.client.model,
                    ) from exc
            return score
        rubric_raw = data.get("rubric") or {}
        rubric, rubric_reasons, na_dimensions = _flatten_rubric(rubric_raw, dim_names=[d.name for d in dims])
        if data.get("total") is not None:
            total: float | None = float(data["total"])
        else:
            total = sum(rubric.values()) / len(rubric) if rubric else None
        if total is None:
            total = 0.0
        correctness = data.get("correctness", "unclear")
        if correctness not in _VALID:
            correctness = "unclear"
        error_type = data.get("error_type")
        is_low_level = data.get("is_low_level", "no")
        rationale = data.get("rationale", "")
        top_issue_1_dim = data.get("top_issue_1_dim")
        top_issue_2_dim = data.get("top_issue_2_dim")
        top_issue_3_dim = data.get("top_issue_3_dim")
        top_issues_desc = data.get("top_issues_desc")

        return SingleScore(
            item_id=item.id,
            model=model_name,
            judge=self.client.cfg.name,
            persona=self.client.cfg.persona,
            run_idx=run_idx,
            rubric=rubric,
            rubric_reasons=rubric_reasons,
            na_dimensions=na_dimensions,
            total=total,
            correctness=correctness,
            error_type=error_type,
            is_low_level=is_low_level,
            rationale=rationale,
            top_issue_1_dim=top_issue_1_dim,
            top_issue_2_dim=top_issue_2_dim,
            top_issue_3_dim=top_issue_3_dim,
            top_issues_desc=top_issues_desc,
            analysis=analysis,
            used_search=reply.used_search,
            tool_trace=reply.tool_trace,
            search_queries=reply.search_queries,
            truncated=reply.truncated,
            latency_ms=latency,
        )

def _skill_labels(skill_router) -> list[tuple[str, str]]:
    """候选 (name, 展示文字)：展示文字优先 Skill 的 display，否则回落 name；去掉 default。"""
    if not skill_router:
        return []
    return [
        (s.name, s.display or s.name)
        for s in skill_router.domain.values()
        if s.name and s.name != "default"
    ]


def _normalize_label(text: str, labels: list[tuple[str, str]], fallback: str) -> str | None:
    """把 LLM 分类输出归一化为 skill name。
    命中兜底出口(fallback)或无法识别 → None，让 category 保持 default、路由走 default 兜底；
    命中某 skill 的 name 或 display → 返回该 name（SkillRouter 按 name 匹配）。

    匹配优先级：精确匹配 > 最长子串匹配（避免短 display 误吞长 display）。
    """
    if not text:
        return None
    text = text.strip()
    if fallback and fallback in text:
        return None
    # 精确匹配（忽略大小写和首尾空白）
    for name, disp in labels:
        if text == name or text == disp:
            return name
    # 子串匹配：取最长的匹配（"电子数码" 优先于 "电子"）
    best, best_len = None, 0
    for name, disp in labels:
        if name in text and len(name) > best_len:
            best, best_len = name, len(name)
        if disp in text and len(disp) > best_len:
            best, best_len = name, len(disp)
    return best

# 垂域分类 few-shot 示例：key 是 skill name（稳定标识），value 是示例 query 列表。
# 渲染时用当前 display name 替换，确保改了 display 后示例自动跟随。
_FEWSHOT: dict[str, list[str]] = {
    "digital_3c": ["哪些手机支持卫星通信？", "某手机今天发布了什么配置？"],
    "search": ["帮我找华为手机参数官网链接"],
    "news": ["今天有哪些重要科技行业新闻？"],
    "lbs_travel": ["规划上海三日游路线"],
    "document": ["总结这份PDF的结论"],
    "music": ["这首歌属于什么风格？"],
    "film_tv": ["这部电影适合儿童看吗？"],
    "automotive": ["宝马X5和奔驰GLE哪个更值得买？"],
    "sports": ["2026年世界杯冠军是谁？"],
    "math_solving": ["解方程 x^2 + 2x - 8 = 0"],
}

async def _classify(item: EvalItem, client, model: str, skill_router=None) -> str | None:
    """轻量垂域分类：未标记 category 时，让裁判从各 Skill 的展示名里选一个；
    若不属于任何一类，输出 default 的展示名（如"通用"）以回落 default。
    候选动态来自 config/skills/*.yaml。只用一次 LLM 调用、不调工具；
    max_tokens=50 防止推理模型被 reasoning 吃光 token。"""
    labels = _skill_labels(skill_router)  # [(name, display_text), ...]
    if not labels:
        return None  # 未配置 Skill → 不分类，回落 default
    # default 作为"不属于任何一类"的兜底出口词（取其 display，缺省为"通用"）
    default_skill = skill_router.domain.get("default")
    fallback = default_skill.display if default_skill and default_skill.display else "通用"
    shown = " / ".join(d for _, d in labels)
    definitions = []
    # 建立 name → display 映射，few-shot 示例和分类原则用
    name_to_disp: dict[str, str] = {}
    for name, display in labels:
        skill = skill_router.domain.get(name)
        rule = (skill.rules or '').strip() if skill else ''
        definitions.append(f"- {display}：{rule or '按用户核心意图判断是否属于该类'}")
        name_to_disp[name] = display
    # 动态渲染 few-shot 示例：用当前 display 名替换硬编码标签
    fewshot_lines: list[str] = []
    for skill_name, queries in _FEWSHOT.items():
        disp = name_to_disp.get(skill_name)
        if not disp:
            continue  # 该 skill 不存在（可能被删除），跳过
        for q in queries:
            fewshot_lines.append(f'- "{q}" → {disp}')
    # 动态渲染分类原则：用当前 display 名
    disp_d3c = name_to_disp.get("digital_3c", "数码3C")
    disp_auto = name_to_disp.get("automotive", "汽车")
    disp_sports = name_to_disp.get("sports", "体育")
    disp_music = name_to_disp.get("music", "音乐")
    disp_film = name_to_disp.get("film_tv", "影视")
    disp_search = name_to_disp.get("search", "搜索")
    disp_news = name_to_disp.get("news", "新闻")
    disp_doc = name_to_disp.get("document", "文档")
    disp_lbs = name_to_disp.get("lbs_travel", "LBS（旅行规划）")
    disp_math = name_to_disp.get("math_solving", "数学解题")
    system = (
        "你是查询意图分类器。请理解用户真正希望得到的结果，而不是只匹配关键词。\n"
        f"只能从以下标签中选择一个：{shown} / {fallback}。\n\n"
        "类别说明：\n" + "\n".join(definitions) + "\n"
        f"- {fallback}：无法明确归入上述类别的通用问答。\n\n"
        "分类原则：\n"
        "1. 优先按用户问题的核心对象和最终交付物分类，不按单个关键词分类。\n"
        f"2. 垂直主题优先：手机/电脑归{disp_d3c}，车型归{disp_auto}，赛事归{disp_sports}，歌曲归{disp_music}，影视作品归{disp_film}。\n"
        f"3. {disp_news}只用于公共事件、时政、财经和社会热点；某款手机或汽车的发布参数仍归对应垂域。\n"
        f"4. {disp_search}只用于用户明确要求找网页、链接、资料、出处或资源；直接回答某垂域事实仍归对应垂域。\n"
        f"5. {disp_doc}用于基于给定文件内容的摘要、抽取、比较、改写或问答。\n"
        f"6. {disp_lbs}用于路线、行程、地点、酒店、景点、餐饮和导航规划。\n"
        f"7. 星期、日期、节假日等日历事实默认归{fallback}；只有明确要求日期计算、间隔计算、日历推导或展示计算过程时才归{disp_math}。\n"
        "8. 同时包含多个意图时，以用户最终希望你交付的核心结果分类。\n\n"
        "对比例子：\n" + "\n".join(fewshot_lines) + "\n\n"
        "在心中完成意图判断后，只输出标签本身，不输出解释、标点或 JSON。"
    )
    try:
        logger.info("classify start: id=%s query=%.120s", item.id, item.question)
        query_text = f"查询：{item.question}"
        if item.context:
            query_text += (
                "\n可信背景条件（由评测样本提供，请作为意图判断前提）："
                f"\n{item.context}"
            )
        with bind_chain_context(module="垂域分类", round=0):
            log_event(
                "垂域分类",
                "开始",
                details={"模型": model, "问题": item.question},
                progress=10,
                progress_message="正在进行垂域分类",
            )
            resp = await stream_chat_completion(
                client,
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": f"{query_text}\n\n标签："},
                    ],
                    "temperature": 0,
                    "max_tokens": 200,
                    "extra_body": {"enable_thinking": False}
                },
                total_timeout_s=15.0,
                max_attempts=3,
            )
        text = (resp.choices[0].message.content or "").strip()
        result = _normalize_label(text, labels, fallback)
        if result:
            logger.info("classify ok: id=%s raw=%r -> skill=%s", item.id, text, result)
        else:
            logger.info("classify fallback: id=%s raw=%r -> default", item.id, text)
        with bind_chain_context(module="垂域分类", round=0):
            log_event(
                "垂域分类",
                "成功",
                details={"模型输出": text, "分类": result or "通用"},
                progress=20,
                progress_message=f"垂域分类完成：{result or '通用'}",
            )
        return result
    except Exception as exc:
        logger.exception("classify failed: id=%s", item.id)
        with bind_chain_context(module="垂域分类", round=0):
            log_event(
                "垂域分类",
                "失败，回退通用分类",
                level=logging.ERROR,
                details={"错误类型": type(exc).__name__, "错误": str(exc)},
                progress=20,
                progress_message="垂域分类失败，已回退通用分类",
            )
        return None
