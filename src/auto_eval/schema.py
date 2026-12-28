"""核心数据模型。

所有跨模块流转的结构都在这里定义，用 pydantic v2。
注意 `EvalItem.reference` 仅用于元评测，禁止流入作答与盲评（见 dataset.to_prompt 的强制隔离）。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator

from .operation_personalization import PROFILE_ATTACHMENT_FIELDS

Correctness = Literal["right", "wrong", "partial", "unclear"]
OperationCorrectness = Literal["ok", "nok", "no_support", "others"]
OperationTaskType = Literal["simple", "complex"]
OperationRoute = Literal["fast_system", "skill", "jarvis", "other"]
OperationRouteStatus = Literal["detected", "uncertain", "insufficient_evidence"]
LowLevel = Literal["yes", "no"]
Winner = Literal["a", "b", "tie"]
Difficulty = Literal["easy", "medium", "hard"]
AnswerCoverage = Literal["complete", "partial", "unclear"]
CardRelation = Literal["direct", "supporting", "weak", "unrelated", "unclear"]
CardSuitability = Literal[
    "suitable",
    "partially_suitable",
    "unsuitable",
    "unclear",
    "not_applicable",
]
ProblemSolved = Literal["ok", "nok", "need_review"]


# --------------------------------------------------------------------------- #
# 评测集
# --------------------------------------------------------------------------- #
class OperationTurn(BaseModel):
    """任务会话的一轮；原始列保留在 source_data，不作为裁判规则。"""

    id: str = ""
    query: str
    answer: str = ""
    context: str | None = None
    user_profile_snapshot: str | dict | None = None
    user_profile_snapshot_attachments: str | None = Field(None, validation_alias=AliasChoices(*PROFILE_ATTACHMENT_FIELDS))
    expected_result: str | None = None
    query_images: list[str] = Field(default_factory=list)
    picture_path: str | None = None
    picture_obs_url: str | None = None
    task_start_time: float
    task_end_time: float
    turn_index: int
    source_line: int | None = None
    source_data: dict[str, Any] = Field(default_factory=dict)


class EvalItem(BaseModel):
    """一条评测题。"""

    id: str
    question: str
    context: str | None = None  # 可选背景/多模态描述
    user_profile_snapshot: str | dict | None = None
    user_profile_snapshot_attachments: str | None = Field(None, validation_alias=AliasChoices(*PROFILE_ATTACHMENT_FIELDS))
    expected_result: str | None = None
    has_ref: bool = True
    reference: str | None = None  # ⚠️ 仅元评测使用，禁止进入作答/盲评
    key_points: list[str] = Field(default_factory=list)  # 可接受要点（仅元评测辅助）
    category: str | list[str] = "default"  # 类目（切片用）
    difficulty: Difficulty = "medium"
    tags: list[str] = Field(default_factory=list)
    trace: str | None = None  # 被测 agent 的推理/工具轨迹（仅过程盲评使用）
    media: list[str] = Field(default_factory=list)  # 任务类评测：录屏/图片本地路径（裁判抽帧后以 image_url 多图盲评）
    query_images: list[str] = Field(default_factory=list)  # 用户随 query 提供的图片；与录屏证据严格隔离
    profile_images: list[list[str]] = Field(default_factory=list)  # 每张画像图的有序切片
    profile_documents: list[dict[str, Any]] = Field(default_factory=list)
    answer_images: list[str] = Field(default_factory=list)  # 当前轮回答截图切片
    turns: list[OperationTurn] = Field(default_factory=list)
    evaluation_scope: Literal["single", "conversation", "latest_turn"] = "single"
    turn_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def categories(self) -> list[str]:
        return [self.category] if isinstance(self.category, str) else list(self.category)


# --------------------------------------------------------------------------- #
# 模型作答
# --------------------------------------------------------------------------- #
class ModelOutput(BaseModel):
    """一个被测模型对一道题的盲答（不含 reference）。"""

    item_id: str
    model: str
    answer: str
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    error: str | None = None  # 调用失败时填错误信息，answer 为空
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.answer)


# --------------------------------------------------------------------------- #
# 盲评：单裁判原始记录（多裁判集成的输入）
# --------------------------------------------------------------------------- #
class SingleScore(BaseModel):
    """单个裁判对「一个答案」的一次 rubric 评分。"""

    item_id: str
    model: str
    judge: str
    persona: str | None = None
    run_idx: int = 0  # 重复采样索引
    rubric: dict[str, int] = Field(default_factory=dict)  # 各维度分（通常 1–5）
    rubric_reasons: dict[str, str] = Field(default_factory=dict)  # 各一级维度打分理由
    na_dimensions: list[str] = Field(default_factory=list)  # 被裁判标记为 N/A（不适用）的一级维度名
    total: float = 0.0
    correctness: Correctness = "unclear"
    error_type: str | None = None
    is_low_level: LowLevel = "no"  # 任务类：意图简单清晰但发生可归责的低级错误
    rationale: str = ""
    top_issue_1_dim: str | None = None  # 首要问题维度
    top_issue_2_dim: str | None = None  # 次要问题维度
    top_issue_3_dim: str | None = None  # 第三问题维度
    top_issues_desc: str | None = None  # 问题描述（按行列出）
    analysis: str = ""  # 裁判深度思考过程（意图理解/理想画像/多角度分析）
    used_search: bool = False
    search_queries: list[str] = Field(default_factory=list)
    tool_trace: list[str] = Field(default_factory=list)  # 评测 agent 的工具调用轨迹
    truncated: bool = False  # 是否被 max_rounds 截断（已强制判定兜底）
    latency_ms: int = 0


class OperationRouteEvidence(BaseModel):
    """一条执行链路及其可追溯的视觉证据。"""

    route: OperationRoute
    evidence_frames: list[int] = Field(default_factory=list)
    evidence: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class OperationCard(BaseModel):
    """录屏中与本次任务相关的一张结果卡及其可见依据。"""

    type: str = "other"
    observed_name: str = ""
    visible_content: str = ""
    target: str = ""
    relation_to_query: Literal["direct", "supporting", "unrelated", "unclear"] = "unclear"
    suitability: Literal["suitable", "unsuitable", "unclear"] = "unclear"
    reason: str = ""
    evidence_frames: list[int] = Field(default_factory=list)


class OperationSingleScore(BaseModel):
    """任务类（录屏）单裁判评分，与问答类判定和错因字段解耦。"""

    item_id: str
    personalization: dict | None = None
    model: str
    judge: str
    persona: str | None = None
    run_idx: int = 0
    rubric: dict[str, int] = Field(default_factory=dict)
    rubric_reasons: dict[str, str] = Field(default_factory=dict)
    na_dimensions: list[str] = Field(default_factory=list)
    total: float | None = None
    task_type: OperationTaskType | None = None
    correctness: OperationCorrectness
    issue_types: list[str] = Field(default_factory=list)
    need_review_cate: list[str] = Field(default_factory=list)
    cards: list[OperationCard] = Field(default_factory=list)
    is_low_level: LowLevel = "no"
    rationale: str = ""
    execution_routes: list[OperationRoute] = Field(default_factory=list)
    route_evidence: list[OperationRouteEvidence] = Field(default_factory=list)
    route_rationale: str = ""
    route_status: OperationRouteStatus = "insufficient_evidence"
    analysis: str = ""
    used_search: bool = False
    search_queries: list[str] = Field(default_factory=list)
    tool_trace: list[str] = Field(default_factory=list)
    truncated: bool = False
    latency_ms: int = 0

    @model_validator(mode="after")
    def require_issue_types_for_non_ok(self):
        if self.correctness != "ok" and not (self.issue_types or self.need_review_cate):
            raise ValueError(f"{self.correctness} 必须提供问题类型或复核原因")
        return self


class RichContentCard(BaseModel):
    """视觉裁判识别到的一张结构化富内容挂卡。"""

    type: str
    entity: str = ""
    visible_content: str = ""
    answer_position: str = ""
    relation_to_query: CardRelation | None = None
    suitability: CardSuitability | None = None
    suitability_score: int | None = Field(default=None, ge=1, le=5)
    reason: str = ""
    evidence_frames: list[int] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RichContentSuperlink(BaseModel):
    """回答区域中一处可点击蓝色文字；同一处跨帧重复只保留一条。"""

    text: str
    answer_position: str = ""
    surrounding_context: str = ""
    evidence_frames: list[int] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RichContentObservation(BaseModel):
    """一次垂域视觉评测视频识别结果。"""

    answer_coverage: AnswerCoverage = "unclear"
    visual_description: str = ""  # 纯客观视觉描述（Part 1），不包含评价性语言
    cards: list[RichContentCard] = Field(default_factory=list)
    superlinks: list[RichContentSuperlink] = Field(default_factory=list)
    needs_review: bool = False
    review_reason: str = ""
    card_suitability: str = ""  # Part 2：卡片是否合适（"ok"/"nok"/""）
    card_suitability_reason: str = ""  # Part 2：卡片是否合适的原因
    superlink_suitability: str = ""  # Part 2：Superlink是否合适（"ok"/"nok"/""）
    superlink_suitability_reason: str = ""  # Part 2：Superlink是否合适的原因
    problem_solved: str = ""  # Part 2：是否解决了用户问题（"ok"/"nok"/"need_review"）
    problem_solved_reason: str = ""  # Part 2：评价的原因
    answer_issues: str = ""  # Part 2：回答的内容有什么问题（分类标签：具体描述）
    rationale: str = ""


class SinglePair(BaseModel):
    """单个裁判对「一对答案」的一次成对盲比较。

    `order` 记录呈现给裁判时 model_a/model_b 的左右顺序，用于位置偏差分析；
    `winner` 始终相对于固定的 (model_a, model_b) 归一化。
    """

    item_id: str
    model_a: str
    model_b: str
    judge: str
    run_idx: int = 0
    order: Literal["ab", "ba"] = "ab"
    winner: Winner = "tie"
    rationale: str = ""


# --------------------------------------------------------------------------- #
# 盲评：聚合结论（多裁判集成后）
# --------------------------------------------------------------------------- #
class Verdict(BaseModel):
    """一道题 × 一个模型的聚合盲评结论。"""

    item_id: str
    model: str
    rubric: dict[str, float] = Field(default_factory=dict)  # 各维度均分
    rubric_reasons: dict[str, str] = Field(default_factory=dict)  # 各一级维度打分理由（多裁判合并）
    na_dimensions: list[str] = Field(default_factory=list)  # 多裁判共识的 N/A 维度（所有裁判均标 N/A）
    total: float = 0.0
    correctness: Correctness = "unclear"
    error_type: str | None = None
    is_low_level: LowLevel = "no"
    rationale: str = ""
    top_issue_1_dim: str | None = None
    top_issue_2_dim: str | None = None
    top_issue_3_dim: str | None = None
    top_issues_desc: str | None = None
    # —— 可靠性信号 —— #
    n_judges: int = 0
    judges_agreement: float | None = None  # 多裁判一致率（0–1）
    repeat_std: float | None = None  # 同裁判重复采样的总分标准差
    low_agreement: bool = False  # 一致率/稳定性低于阈值 → 标红人工复核
    single_scores: list[SingleScore] = Field(default_factory=list)
    # —— 主席仲裁（仅 low_agreement 触发；仲裁后 correctness/total/rubric 即主席最终结论）—— #
    arbitrated: bool = False
    arbitrator_confidence: float | None = None
    arbitrator_rationale: str | None = None


class OperationVerdict(BaseModel):
    """任务类（录屏）聚合结论。"""

    item_id: str
    personalization: dict | None = None
    model: str
    rubric: dict[str, float] = Field(default_factory=dict)
    rubric_reasons: dict[str, str] = Field(default_factory=dict)
    na_dimensions: list[str] = Field(default_factory=list)
    total: float | None = None
    task_type: OperationTaskType | None = None
    correctness: OperationCorrectness
    issue_types: list[str] = Field(default_factory=list)
    need_review_cate: list[str] = Field(default_factory=list)
    cards: list[OperationCard] = Field(default_factory=list)
    is_low_level: LowLevel = "no"
    rationale: str = ""
    execution_routes: list[OperationRoute] = Field(default_factory=list)
    route_evidence: list[OperationRouteEvidence] = Field(default_factory=list)
    route_rationale: str = ""
    route_status: OperationRouteStatus = "insufficient_evidence"
    n_judges: int = 0
    judges_agreement: float | None = None
    repeat_std: float | None = None
    low_agreement: bool = False
    single_scores: list[OperationSingleScore] = Field(default_factory=list)
    arbitrated: bool = False
    arbitrator_confidence: float | None = None
    arbitrator_rationale: str | None = None

    @model_validator(mode="after")
    def require_issue_types_for_non_ok(self):
        if self.correctness != "ok" and not (self.issue_types or self.need_review_cate):
            raise ValueError(f"{self.correctness} 必须提供问题类型或复核原因")
        return self


class PairResult(BaseModel):
    """一道题上 (model_a vs model_b) 的聚合成对比较结果。"""

    item_id: str
    model_a: str
    model_b: str
    a_wins: int = 0
    b_wins: int = 0
    ties: int = 0
    winner: Winner = "tie"  # 多数投票归一化结果
    win_rate_a: float = 0.0  # a 的胜率 = a_wins / (a_wins+b_wins+ties)，tie 计半
    rationale: str = ""
    agreement: float | None = None
    bidirectional_consistent: bool = True  # 双向比较是否一致
    low_agreement: bool = False
    single_pairs: list[SinglePair] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 元评测（用 reference 校验评测 agent 本身）
# --------------------------------------------------------------------------- #
class MetaResult(BaseModel):
    """一道题 × 一个模型的元评测：盲评结论 vs 参考答案客观真值。"""

    item_id: str
    model: str
    has_ref: bool
    category: str = "default"
    difficulty: Difficulty = "medium"
    # 客观真值（由 reference 派生）
    objective: dict[str, float] = Field(default_factory=dict)  # {em, f1, sim}
    objective_correct: Literal["right", "wrong", "partial", "na"] = "na"
    # 盲评结论
    judge_correctness: Correctness | None = None
    judge_total: float | None = None
    # 对照
    agree: bool | None = None  # 盲判对错 == 客观对错
    delta_total_vs_sim: float | None = None  # 盲评分(归一) − 语义相似度


# --------------------------------------------------------------------------- #
# 运行级配置与产物索引
# --------------------------------------------------------------------------- #
class RunManifest(BaseModel):
    """一次运行的元信息，写入 runs/<run_id>/manifest.json。"""

    run_id: str
    dataset: str
    n_items: int
    models: list[str]
    judges: list[str]
    started_at: str
    finished_at: str | None = None
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
