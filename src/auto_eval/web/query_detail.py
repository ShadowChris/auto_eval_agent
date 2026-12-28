"""逐题详情只投影实际调用记录，不用当前评估标准重建历史提示词。"""
from .history import load_item_judge_calls
from .operation_export_fields import operation_display_inputs


def query_detail(snapshot: dict, index: int) -> dict:
    item = snapshot["items"][index]
    base = f"/api/eval/{snapshot['task_id']}/items/{index}"
    # 只允许预览本题已登记的媒体。历史重跑可能使用了不同文件。
    frames = {}
    answers = {}
    profiles = {}
    resources = []
    variants = item.get("group_variants") or [{"item": item}]
    for group, variant in enumerate(variants):
        source = variant.get("item") or {}
        suffix = f"&group_index={group}" if item.get("group_variants") else ""
        tiles = [path for image in source.get("_profile_images") or [] for path in image]
        for n, path in enumerate(tiles):
            profiles[str(path)] = f"{base}/export?format=profile_tile&image_index={n}{suffix}"
        archive = source.get("_answer_image") or {}
        for n, path in enumerate(archive.get("tiles") or []):
            answers[str(path)] = f"{base}/export?format=answer_tile&image_index={n}{suffix}"
        resources.append({
            **({"profile_files": source["_profile_files"]} if source.get("_profile_files") else {}),
            **({"answer_source": archive["source"]} if archive.get("source") else {}),
            "name": variant.get("group_name") or variant.get("group_id") or f"组 {group+1}",
            "index": group if item.get("group_variants") else None,
            "has_video": bool(source.get("video_path") or source.get("media")),
            "frame_count": len(source.get("frames") or []),
        })
        for n, path in enumerate(source.get("frames") or []):
            frames[str(path)] = f"{base}/frames/{n}?group_index={group}"
    paths = [path for turn in item.get("turns") or [item] for path in turn.get("query_images") or []]
    images = {str(path): f"{base}/export?format=query_image&image_index={n}" for n, path in enumerate(paths)}
    calls = []
    for record in reversed(load_item_judge_calls(snapshot, index)["judge_calls"]):
        call = {key: record[key] for key in (
            "ts", "attempt_no", "request_id", "judge", "model", "provider_name", "status",
            "system", "user", "model_raw_output", "error", "latency_s", "standard_version",
            "keyframe_version", "correctness", "rationale", "issue_types", "need_review_cate",
            "total", "rubric", "rubric_reasons", "personalization", "personalization_overall",
            "local_source_citation", "cards", "is_low_level", "answer", "query",
        ) if key in record}
        call["rounds"] = [
            {k: row[k] for k in ("round", "content", "usage", "finish_reason", "error") if k in row}
            for row in record.get("llm_rounds") or []
        ]
        roles = record.get("image_roles") or []
        call["media"] = []
        for n, path in enumerate(record.get("image_refs") or []):
            role = roles[n] if n < len(roles) else "recording_frame"
            label, urls = {"profile_image": ("用户预制图", profiles), "query_image": ("用户图片", images), "answer_image": ("回答截图", answers)}.get(
                role, ("录屏帧", frames)
            )
            call["media"].append({
                "label": label,
                "url": urls.get(str(path)),
            })
        # 消息中的图片已由日志层换成引用；保留图文交错次序及各轮工具消息。
        call["messages"] = [
            {k: msg[k] for k in ("role", "content", "tool_calls", "tool_call_id") if k in msg}
            for msg in record.get("messages") or []
        ]
        calls.append(call)
    return {
        "resources": resources,
        "inputs": {**operation_display_inputs(item), "context": item.get("context"),
                   "answer": item.get("answer") or item.get("agent_statement")},
        "calls": calls,
    }
