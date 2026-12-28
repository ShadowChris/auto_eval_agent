"""任务类可选个性化输入、独立评分与展示。"""
from collections import Counter
from typing import Any


BASE_DIMENSIONS = {"satisfaction": "个性化满足度", "privacy": "隐私保护"}
CITATION = "local_source_citation"
DIMENSIONS = {**BASE_DIMENSIONS, CITATION: "有据可依-本机来源"}
OVERALL = "个性化综合评估"
LABELS = {5: "ok", 3: "pok", 1: "nok"}
DISPLAY_COLUMNS = (OVERALL, DIMENSIONS[CITATION], f"理由_{DIMENSIONS[CITATION]}") + tuple(
    col for name in BASE_DIMENSIONS.values() for col in (name, f"理由_{name}")
)
PROFILE_ATTACHMENT_FIELDS = ("user_profile_snapshot_attachments", "user_profile_snapshot_picture")
INPUT_FIELDS = {"user_profile_snapshot": ("user_profile_snapshot", "user_profile", "用户画像", "用户信息"),
                "user_profile_snapshot_attachments": PROFILE_ATTACHMENT_FIELDS,
                "expected_result": ("expected_result", "GT", "预期结果")}


def has_user_profile(snapshot: str | dict | None, images: list[list[str]] | None, documents: list[dict] | None = None) -> bool:
    """仅文字画像或已加载的预制附件触发个性化，GT 和回答长图不触发。"""
    return bool(images or documents or (snapshot.strip() if isinstance(snapshot, str) else snapshot))


def answer_images_enabled(*, personalized: bool) -> bool:
    """回答长图的统一开关，下载和模型输入共用。"""
    return personalized


def profile_picture_urls(value: str | None) -> list[str]:
    """按输入顺序读取画像链接，忽略空项和重复链接。"""
    return list(dict.fromkeys(part.strip() for part in (value or "").replace("；", ";").split(";") if part.strip()))


def personal_input_values(row: dict, *, fallback: dict | None = None) -> dict:
    """统一字段优先级；仅历史展示和导出传入原始数据作为兜底。"""
    sources = []
    for container in (row, fallback):
        if isinstance(container, dict):
            sources.append(container)
            if isinstance(container.get("metadata"), dict):
                sources.append(container["metadata"])
    result = {}
    for key, fields in INPUT_FIELDS.items():
        if key == "user_profile_snapshot_attachments":
            # 字段优先级高于层级：metadata 中的新列也优先于顶层旧列。
            candidates = (src[field] for field in fields for src in sources if field in src)
            value = next((v for v in candidates if v is not None
                          and (not isinstance(v, str) or profile_picture_urls(v))), None)
        else:
            value = next((src[field] for src in sources for field in fields if field in src), None)
        if isinstance(value, str):
            value = value.strip()
        if value is None or value == "" or value == {}:
            continue
        result[key] = value
    return result


def personal_inputs(row: dict) -> dict:
    """只读取专用字段，不从 context、历史判定或 reference 推断要求。"""
    result = personal_input_values(row)
    for key, value in result.items():
        if not isinstance(value, str) and not (key == "user_profile_snapshot" and isinstance(value, dict)):
            raise ValueError(f"{key} 必须是文本" + ("或 JSON 对象" if key == "user_profile_snapshot" else ""))
    return result


def _skip_citation(scores: dict) -> bool:
    """基于满足度而非综合分决定是否跳过；保留模型原始输出供复核。"""
    if (scores.get("satisfaction") or {}).get("score") != 1:
        return False
    scores[CITATION] = {"score": None, "reason": "个性化满足度为 nok，本机来源不评分"}
    return True


def parse_personalization(data: Any, *, citation: bool = True) -> dict:
    result = {}
    for key in (DIMENSIONS if citation else BASE_DIMENSIONS):
        if key == CITATION and _skip_citation(result):
            continue
        entry = data.get(key) if isinstance(data, dict) else None
        if not isinstance(entry, dict) or "score" not in entry:
            raise ValueError(f"缺少 personalization.{key}.score")
        score, reason = entry["score"], entry.get("reason")
        if score is not None and (type(score) is not int or score not in LABELS):
            raise ValueError(f"{key} 只允许 1、3、5 或 null")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"缺少 {key} 评分理由")
        result[key] = {"score": score, "reason": reason.strip()}
    return result


def aggregate_personalization(scores: list, gated: bool) -> dict | None:
    records = [s.personalization for s in scores if s.personalization]
    if not records:
        return None
    if gated:
        return gate_scores(citation=any(CITATION in r for r in records))
    result = {}
    for key in DIMENSIONS:
        votes = [r[key] for r in records if key in r]
        if not votes:
            continue
        winner = Counter(v["score"] for v in votes).most_common(1)[0][0]
        result[key] = next(v for v in votes if v["score"] == winner)
    if CITATION in result:
        _skip_citation(result)
    return result


def gate_scores(*, citation: bool = True) -> dict:
    return {key: {"score": None, "reason": "录屏输入门禁未通过，不评分"}
            for key in (DIMENSIONS if citation else BASE_DIMENSIONS)}


def overall_score(scores: dict) -> int | None:
    """仅根据两项最终分计算；单项合格不能替代另一项缺失的评分。"""
    values = [(scores.get(key) or {}).get("score") for key in BASE_DIMENSIONS]
    if 1 in values:
        return 1
    if 3 in values:
        return 3
    return 5 if all(value == 5 for value in values) else None


def personalization_labels(result: dict) -> dict[str, str | None]:
    """下游消费的档位；没有评分时不将缺失值误判为 nok。"""
    scores = {} if result.get("error") else result.get("personalization") or {}
    return {
        "personalization_overall": LABELS.get(overall_score(scores)),
        CITATION: LABELS.get((scores.get(CITATION) or {}).get("score")),
        "personalization_satisfaction": LABELS.get((scores.get("satisfaction") or {}).get("score")),
        "privacy_protection": LABELS.get((scores.get("privacy") or {}).get("score")),
    }


def display_scores(result: dict) -> dict:
    fields = {OVERALL: personalization_labels(result)["personalization_overall"] or ""}
    for key, name in DIMENSIONS.items():
        entry = (result.get("personalization") or {}).get(key) or {}
        fields[name] = LABELS.get(entry.get("score"), "")
        fields[f"理由_{name}"] = entry.get("reason", "")
    return fields


def personal_statistics(rows: list[dict]) -> dict:
    records = [r["personalization"] for r in rows if r.get("personalization")]
    if not records:
        return {}
    def summarize(name: str, values: list) -> dict:
        counts = Counter(v for v in values if v in LABELS)
        n = sum(counts.values())
        return {
            "dimension": name, "count": n,
            "mean": round(sum(v * c for v, c in counts.items()) / n, 2) if n else None,
            **{f"{label}_rate": counts[v] / n if n else None for v, label in LABELS.items()},
        }

    return {
        "personalization_metrics": [
            summarize(OVERALL, [overall_score(r) for r in records]),
            summarize(DIMENSIONS[CITATION], [(r.get(CITATION) or {}).get("score") for r in records]),
        ],
        "personalization_rows": [
            summarize(name, [(r.get(key) or {}).get("score") for r in records])
            for key, name in BASE_DIMENSIONS.items()
        ],
    }
