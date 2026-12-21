"""任务类可选个性化输入、独立评分与展示。"""
from collections import Counter
from typing import Any


DIMENSIONS = {"satisfaction": "个性化满足度", "privacy": "隐私保护"}
LABELS = {5: "ok", 3: "pok", 1: "nok"}
DISPLAY_COLUMNS = tuple(col for name in DIMENSIONS.values() for col in (name, f"理由_{name}"))
INPUT_FIELDS = {"user_profile_snapshot": ("user_profile_snapshot", "user_profile", "用户画像", "用户信息"),
                "expected_result": ("expected_result", "GT", "预期结果")}


def personal_inputs(row: dict) -> dict:
    """只读取专用字段，不从 context、历史判定或 reference 推断要求。"""
    metadata = row.get("metadata")
    sources = [row, metadata] if isinstance(metadata, dict) else [row]
    result = {}
    for key, fields in INPUT_FIELDS.items():
        value = next((src[field] for src in sources for field in fields if field in src), None)
        if isinstance(value, str):
            value = value.strip()
        if value is None or value == "" or value == {}:
            continue
        if not isinstance(value, str) and not (key == "user_profile_snapshot" and isinstance(value, dict)):
            raise ValueError(f"{key} 必须是文本" + ("或 JSON 对象" if key == "user_profile_snapshot" else ""))
        result[key] = value
    return result


def parse_personalization(data: Any) -> dict:
    result = {}
    for key in DIMENSIONS:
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
        return gate_scores()
    result = {}
    for key in DIMENSIONS:
        votes = [r[key] for r in records]
        winner = Counter(v["score"] for v in votes).most_common(1)[0][0]
        result[key] = next(v for v in votes if v["score"] == winner)
    return result


def gate_scores() -> dict:
    return {key: {"score": None, "reason": "录屏输入门禁未通过，不评分"} for key in DIMENSIONS}


def personalization_labels(result: dict) -> dict[str, str | None]:
    """下游消费的档位；没有评分时不将缺失值误判为 nok。"""
    scores = {} if result.get("error") else result.get("personalization") or {}
    return {
        "personalization_satisfaction": LABELS.get((scores.get("satisfaction") or {}).get("score")),
        "privacy_protection": LABELS.get((scores.get("privacy") or {}).get("score")),
    }


def display_scores(result: dict) -> dict:
    fields = {}
    for key, name in DIMENSIONS.items():
        entry = (result.get("personalization") or {}).get(key) or {}
        fields[name] = LABELS.get(entry.get("score"), "")
        fields[f"理由_{name}"] = entry.get("reason", "")
    return fields


def personal_statistics(rows: list[dict]) -> dict:
    records = [r["personalization"] for r in rows if r.get("personalization")]
    if not records:
        return {}
    summary = []
    for key, name in DIMENSIONS.items():
        values = [(r.get(key) or {}).get("score") for r in records]
        counts = Counter(v for v in values if v in LABELS)
        n = sum(counts.values())
        summary.append({
            "dimension": name, "count": n,
            "mean": round(sum(v * c for v, c in counts.items()) / n, 2) if n else None,
            **{f"{label}_rate": counts[v] / n if n else None for v, label in LABELS.items()},
        })
    return {"personalization_rows": summary}
