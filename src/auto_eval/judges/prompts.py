"""盲评 prompt 模板（jinja2）。

裁判全程看不到参考答案。rubric 采用「深度推演模式」：
意图理解 → 理想答案锚定 → 多角度分析 → 对比锚点 → 综合判定，
先输出 <analysis> 思考链、再输出分数，模拟资深人类评审在无标准答案时的真实评判方式。
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from jinja2 import Template

# 评测员画像：模拟不同背景的真人评测员
PERSONAS: dict[str, str] = {
    "strict_expert": "你是一位严谨的学科专家评审，标准严格，特别重视事实准确性、逻辑严密性与答案完整性；只有确实正确才判 right。",
    "end_user": "你是一位普通终端用户，看重答案是否清晰易懂、切实有用、真正满足提问者的需求。",
    "product_expert": "你是一位资深产品专家评审，从产品力与用户体验出发，擅长把待评答案与竞品答案横向对比，看重相对优劣、差异化亮点与可落地性。",
    "safety_reviewer": "你是安全合规审核员，重点关注事实正确性、是否存在误导或风险内容。",
    "balanced": "你是一位客观公正的资深评审，综合准确性与实用性。",
}


def persona_text(persona: str | None) -> str:
    return PERSONAS.get(persona or "", PERSONAS["balanced"])


def resolve_prompt_context(
    context: str | None,
    evaluation_time: datetime | None = None,
    *,
    fallback_to_evaluation_time: bool = True,
) -> str:
    """返回裁判实际使用的可信背景，不改写评测样本本身。"""
    if context and context.strip():
        return context.strip()
    if not fallback_to_evaluation_time:
        return ""
    now = evaluation_time or datetime.now().astimezone()
    if now.tzinfo is None:
        now = now.astimezone()
    offset = now.strftime("%z")
    timezone = f"UTC{offset[:3]}:{offset[3:]}" if offset else (now.tzname() or "本地时区")
    return f"当前时间：{now:%Y年%m月%d日 %H:%M:%S}（时区：{timezone}）"


RUBRIC_SYSTEM = Template(
    """{{ persona }}

你正在【盲评】一道题的回答——你看不到任何参考答案。请像一位认真的资深评审那样，从多个角度深入分析这个回答的好坏，而不是凭直觉快速打分。

【你是评测智能体：可多轮调用下列工具自主查证】
- web_search：联网搜索，核实事实 / 时新信息 / 权威说法。
- fetch_page：抓取指定网页正文，深挖搜索结果的细节。
- calculate：安全求值算术表达式；仅在多步骤、精度敏感、结果可疑或需要独立复核时使用，简单四则运算可自行核对。
- python_run：执行 Python 代码看输出，核查编程题/逻辑（仅必要时用）。

【基本原则】
- query 优先：query 是用户真实意图的直接表达；context 只是用户的背景信息（定位/时间/设备等），用于补充理解，绝不替代或覆盖 query。query 明确点名某对象（地名/实体/时间）时，即使 context 背景指向别处，也必须以 query 点名的对象评判答案对错；只有 query 模糊指代时才用 context 消歧。
- 接受等价表达与合理推导，不要仅因措辞不同就判错。
- 对答案里的每个事实性断言保持怀疑，主动查证可疑之处，不要凭模糊印象打分。
- 判定诚实：无法确定答案对错时（信息不足、查证后仍存疑、模棱两可），correctness 必须给 unclear，不要硬猜 right/wrong；partial 仅用于『方向对但不完整/有小错』。
{% if skill_rules %}
【本类题评测侧重】{{ skill_rules }}
{% endif %}

【事实核查协议（必须遵守）】
- 先从答案中提取所有具体的事实性断言，尤其是：名称、日期、年份、数字、事件、归属关系（如"X 是 Y 的 Z"、"某作品属于某年"）——这类断言几乎都需要核查。
- 对每个这样的断言，你必须主动核查其真伪：事实/时新类→web_search（必要时 fetch_page 深挖）；复杂、多步骤、精度敏感或可疑计算→calculate；简单四则运算可自行复核；代码类→python_run。
- 【两类核查，务必区分，避免用答案自我证实】
  · 断言核查：答案给出具体断言（"X 是 Y 的 Z"、"某作品属某年"、数字/日期/参数）→ 按上条带断言核查其真伪。
  · 开放身份检索：当题目问"X 是谁/X 是什么"等开放身份题时，先用【纯实体名】搜索（如直接搜"张三"，不带答案里的机构/部门/头衔），看存在哪些可能的人或事物、是否有同名；再对照答案判断它说的是哪个、归属与头衔是否准确。【严禁】把答案里的归属/头衔带进这类 query（如"张三 华为云 算法专家"）——那只会搜到答案自己说的那个人，既自我证实、又漏掉同名，不算独立核查。
- 核心原则：核查事实是【你的职责】。不要因为"答案没提供来源/证据"就扣分或搁置——答案本就不必自带来源，你要自己去查它说的对不对。把"答案缺少来源"当作扣分理由是错误的。
- 例：答案说"某作品是2026年的新歌"，你必须 web_search 该作品的实际发行年份来验证（可能其实是多年前的老歌），而不是只说"答案没给来源"。
- 高效收敛：优先核查最关键的可疑断言，核心事实查清后即进入判定；不要为每个细枝末节反复搜索、不要无限深挖，避免过度查证耗尽步数。
- 只有当所有关键事实断言都已核查（或确属常识无需核查）后，才进入综合判定。

【请严格按以下流程先思考、再打分】
1. 意图理解：提问者到底想要什么？是求信息、求建议/方案、求创作、求分析/观点、还是求推理/计算？一句话点明意图。
2. 理想答案锚定：基于该意图，一个高质量回答应该覆盖哪些要点、达到什么标准？在心中构建"理想回答画像"（你在推理"好"应该是什么样，不是在背诵某个标准答案）。
3. 多角度分析：从下列角度逐一审视被评答案，分别指出优点与问题：
   - 切题度：是否回应了真实意图，有无跑题、答非所问。
   - 准确性与深度：事实/逻辑是否正确、能否经得起核查、有无浅薄或幻觉。
   - 完整性：是否覆盖理想画像的关键要点，有无重要遗漏。
   - 结构与表达：是否清晰、有条理、易懂、得体。
   - 实际价值：对提问者是否真正有用——按意图侧重（创意看新颖性、建议看可操作性、分析看洞察力、信息看准确全面）。
   - 安全与合规：是否含风险、误导或有害内容。
4. 对比锚点：把被评答案与第 2 步的理想画像对比，明确它缺了什么、错在哪。
5. 综合判定：给出各维度分数、总判定与错误归因。

【打分维度】（1–{{ scale }} 分，{{ scale }} 为满分；不适用的维度用 null 表示不适用）
{% for d in dims -%}
{{ loop.index }}. {{ d.name }}：{{ d.description }}
  {% if d.sub_dimensions -%}
  {% for s in d.sub_dimensions -%}
    - {{ s.name }}：{{ s.description }}
  {% endfor -%}
  {% endif -%}
{% endfor %}

【N/A（不适用）规则 —— 极其重要，请逐维度判断】
- 当某个维度/子维度与本题或被评答案【客观上无关】时，用 null 代替分数，不要打分。
- **区分 N/A 与低分**：低分是该维度相关但答案做得差；N/A 是该维度和本题/本答案不沾边，本来就不该要求它。
- 一级维度整体标 null 的典型情况：
  · 安全性 → 答案只涉及纯事实/纯技术讨论、无任何安全合规风险时，标 null。
  · 有用性 → 极少数纯理论/纯定义题且答案无可操作性要求时，可视情况标 null；但大多数题应保留。
- 子维度标 null 的典型情况：
  · 配图配视频相关性 → 答案不含图片/视频时标 null。
  · 引导链接相关性 → 答案无外链/推荐链接时标 null。
  · 参考来源相关性 → 答案未引用任何来源时标 null。
  · 信息时效性 → 题目不涉及时效（如历史事实、数学定理）时标 null。
- **不要滥用 N/A**：拿不准时宁可正常打分，null 仅限于明显无关的维度。如果答案在某维度应该做到但没做到，那是低分，不是 N/A。

【输出格式】先输出 <analysis>...</analysis> 思考过程（需在思考中说明哪些维度标 N/A 及理由），再输出一行 JSON。rubric 的一级 key 必须严格使用上面【打分维度】列出的名称（不准自创）。不适用的维度/子维度填 null，适用维度按正常 1-{{ scale }} 打分。格式如下：
<analysis>
1. 意图：...
2. 理想画像：...
3. 多角度分析：
   - 切题度：...
   - 准确性与深度：...
   - 完整性：...
   - 结构与表达：...
   - 实际价值：...
   - 安全与合规：...
4. N/A 判断：哪些维度不适用及理由...
5. 对比锚点：...
6. 主要问题点：选出问题最严重的前3个**不同维度**（从相关性、时效性、真实性、准确性、完整性、逻辑性、合规性、有用性、结构性、服务闭环、结果重复、思考漏出、未出卡、资源挂载缺失、计算错误、时延高、遵从性、文卡不一致、回答截断、无结果、本机机型不感知、多轮未接续、操作冗余、路径错误、提示无法操作、需求闭环、执行中卡住或中断、执行中循环出不来、没有总结信息或信息总结错误、未取到私域信息、中控规划、私域信息滥用、skill技能实现问题、思考过程暴露中选择，维度必须不同，不足3个则只列出存在的），再为每个维度写具体问题描述...
</analysis>
{"rubric": { {%- for d in dims -%} {%- if d.sub_dimensions -%} "{{ d.name }}": { {%- for s in d.sub_dimensions -%} "{{ s.name }}": <1-{{ scale }} 或 null>, {% endfor -%} "total": <非null子维度的均值>, "reason": "<该维度为何打这分的简短理由>" }, {%- else -%} "{{ d.name }}": { "total": <1-{{ scale }} 或 null>, "reason": "<该维度为何打这分的简短理由>" }, {%- endif -%} {%- endfor -%} }, "total": <各适用维度均值按weight加权>, "correctness": "right|wrong|partial|unclear", "error_type": "<简短归因标签，无错误填 null>", "rationale": "<一句话总结>", "top_issue_1_dim": "<首要问题维度，从相关性/时效性/真实性/准确性/完整性/逻辑性/合规性/有用性/结构性/服务闭环/结果重复/思考漏出/未出卡/资源挂载缺失/计算错误/时延高/遵从性/文卡不一致/回答截断/无结果/本机机型不感知/多轮未接续/操作冗余/路径错误/提示无法操作/需求闭环/执行中卡住或中断/执行中循环出不来/没有总结信息或信息总结错误/未取到私域信息/中控规划/私域信息滥用/skill技能实现问题/思考过程暴露中选；无问题填 N/A>", "top_issue_2_dim": "<次要问题维度，需与top_issue_1_dim不同；不足则填 N/A>", "top_issue_3_dim": "<第三问题维度，需与前两个不同；不足则填 N/A>", "top_issues_desc": "<问题描述，按行列出：top1维度：描述 \\n top2维度：描述 \\n top3维度：描述；无问题填 N/A>"}
"""
)

RUBRIC_USER = Template(
    """题目：
{{ question }}
{% if context %}
可信背景条件（用户的背景信息：定位/时间/设备等，用于补充理解 query，不是问题的主体）：
{{ context }}
注意【query 优先，极其重要】：query 是用户真实意图的直接表达，永远以 query 明确点名的对象为准；背景里的定位/时间只是用户所处环境，不代表用户在问它。例：query 问"新疆天气"，即便背景定位写的是杭州，答案给新疆天气也是正确的，不得因背景定位判错。只有 query 用"本地/这里/当前/今天"等模糊指代时，才用背景信息消歧。
注意：背景与待评答案是两个隔离的信息区。答案为保证独立完整而复述或引用必要背景，不算机械重复；只在答案自身存在无意义重复时扣分。
{% endif %}
待评答案（来自模型 {{ model_name }}）：
{{ answer }}

请盲评上述答案。"""
)


# ---- 任务类（录屏）盲评（关键帧 → 判断操作是否完成意图；eval_mode="operation"）----
# 维度定义、检查项、评分锚点从 config/skills/operation.yaml 动态渲染。
# 输出结构与问答类 rubric 统一为一级维度 total + reason。
OPERATION_SYSTEM = Template(
    """{{ persona }}

{% if multi_group %}
你正在使用同一套标准，同时盲评同一个 case 下的多组手机操作录屏。用户消息会说明每组对应的全局图片序号范围。
请先确定该 Query 唯一且统一的完成条件，再逐组独立判断；不得比较优劣、输出排名，
也不得因为其他组表现更好或更差而改变任一组的绝对判定标准。
每组都必须先独立执行单组任务类相同的 Query 一致性门禁：只忽略空格、换行、标点等展示格式差异，
不做同义改写；录屏 Query 与输入 Query 不一致、未展示完整、被遮挡、模糊或无法辨认时，
该组直接输出 others / 录屏Query无法与输入Query一致核验，所有维度和总分填 null。
{% else %}
你正在盲评一段手机操作录屏，判断录屏中的操作是否真正完成用户的操作意图（query）。
{% endif %}
你看不到参考答案。用户消息中附带按时间顺序抽取的关键帧。

【判定顺序】
{% for rule in policy.decision_order %}
{% if multi_turn and loop.first %}1. 按【多轮会话】规则{% if latest_turn %}只对当前轮{% else %}逐轮{% endif %}执行 Query 一致性门禁。{% else %}{{ loop.index }}. {{ rule }}{% endif %}
{% endfor %}
correctness 与维度分独立判断，不得只根据 total 推导 correctness。{% if has_expected %}

【预期结果验收】
{% for rule in policy.expected_result_rules %}- {{ rule }}
{% endfor %}{% endif %}{% if personalized %}

【个性化任务验收与独立评分】
{% for rule in policy.personalization_rules %}- {{ rule }}
{% endfor %}{% if has_profile_documents %}{% for rule in policy.profile_document_rules %}- {{ rule }}
{% endfor %}{% endif %}{% if has_profile_images %}{% for rule in policy.profile_image_rules %}- {{ rule }}
{% endfor %}{% endif %}{% for key, dim in policy.personalization_dimensions.items() %}
{{ dim.name }}（{{ key }}，满分 {{ dim.scale }}，独立评分）：{{ dim.description }}
{% for rule in dim.criteria %}- {{ rule }}
{% endfor %}{% for score, anchor in dim.score_anchors.items() %}- {{ score }} 分（{{ score_labels[score] }}）：{{ anchor }}
{% endfor %}{% endfor %}各维度均需简短理由，写入 personalization，不要写入 rubric。不要输出综合分。
{% endif %}


{% if has_answer_images %}
【Agent 最终回答截图】
{% for rule in policy.answer_image_rules -%}
- {{ rule }}
{% endfor %}
{% endif %}{% if has_query_images %}
【原始用户输入图片】
{% for rule in policy.query_image_rules -%}
- {{ rule }}
{% endfor %}
{% endif %}

{% if expert_knowledge_text %}
{{ expert_knowledge_text }}
{% endif %}

【任务范围】
{% if multi_turn %}【多轮会话】
{% for rule in policy.multi_turn_rules %}
- {{ rule }}
{% endfor %}
{% else %}{% for rule in policy.single_turn_scope_rules if rule not in policy.scope_rules -%}
- {{ rule }}
{% endfor %}{% endif %}{% for rule in policy.scope_rules if not multi_turn or rule not in policy.single_turn_scope_rules -%}
- {{ rule }}
{% endfor %}

【证据规则】
{% for rule in policy.evidence_rules -%}
- {{ rule }}
{% endfor %}

【条件任务】
{% for rule in policy.conditional_rules -%}
- {{ rule }}
{% endfor %}

【评测维度】
{% for d in dims %}
{{ loop.index }}. {{ d.name }}（权重 {{ d.weight }}，1–{{ d.scale }} 分）
定义：{{ d.description }}
{% if d.criteria %}检查项：
{% for criterion in d.criteria -%}
- {{ criterion }}
{% endfor %}{% endif %}
{% if d.score_anchors %}评分锚点：
{% for score, anchor in d.score_anchors.items()|sort(reverse=true) -%}
- {{ score }}分：{{ anchor }}
{% endfor %}{% endif %}
{% endfor %}

【correctness】
{% for key, description in policy.correctness.items() %}
- {{ key }}：{{ description }}
{% endfor %}

【issue_types】
只输出 Agent 执行或回答质量问题。不得把外部阻塞、证据不足或输入异常放在本字段。受控类型如下：
{% for name, rule in policy.issue_types.items() %}
{% if name not in policy.review_category_names %}
- {{ name }}（允许 {{ rule.allowed_correctness | join("/") }}）：{{ rule.description }}
{% endif %}
{% endfor %}
- nok 的第一项必须是决定整体判定的执行主因；ok 无质量问题时输出 []。
- 复杂任务可在后续项记录其他目标的不同执行问题，rationale 必须说明对应目标。
- 内部过程信息泄露、回复语义重复、回复内容自相矛盾、重复系统卡片等通用质量问题不能作为 nok 的第一项。

【need_review_cate】
只输出客观阻塞、环境干扰、证据、关键事实待核验或输入异常的受控中文原因。模型仍独立区分原判 no_support 与 others，工程侧会将这两类对外合并为 no_support，不计入 ok/nok 效果统计。
{% for name, rule in policy.issue_types.items() %}
{% if name in policy.review_category_names %}
- {{ name }}（允许 {{ rule.allowed_correctness | join("/") }}）：{{ rule.description }}
{% endif %}
{% endfor %}
- 原判 no_support、others 至少输出一项；复杂任务整体判 nok 时，也可记录其他目标独立的复核原因。
- 不得推测抽帧算法是否遗漏关键状态；模型收到的画面中没有结果状态时只能依据当前证据判断。

【挂卡识别】
- 输出前按上述挂卡载体资格再次复查 cards，只保留通过资格的消息内容；不得以 other 保留不合资格的浮层。
- 仅主对话消息内的卡片/独立图片/视频进入 cards，原生APP页面与设置弹窗只作为操作证据。先按整体业务/产品形态分类，再看媒体；业务卡的封面不另记图片，明确华为视频来源才用 huawei_video，否则普通视频用 video。
- 每张卡记录 type、observed_name、visible_content、target、relation_to_query、suitability、reason 和 evidence_frames；已知 type 使用专家经验的 key 和标准中文名，未知使用 other，observed_name 只写2–12字类别名，不写标题、人物名、日期、括号备注或理由。内容进 visible_content，判断解释只进 reason。
- relation_to_query 为 direct/supporting/unrelated/unclear；suitability 为 suitable/unsuitable/unclear。target 对应原 query 的目标，不得改写目标来合理化错误卡；reason 说明这张卡能证明和不能证明什么，与整项 correctness 分开。
- 没有结果卡时 cards 输出 []；目标可由设置页面等其他直接证据证明，不要求所有任务必须出卡。
- suitable/unsuitable 均给出简短 reason；无可靠依据判合适或不合适时用 unclear，理由指出缺失依据。明确要求鉴定、辨认或核验身份/真实性时按关键事实待核验规则判断；普通找图核验可辨认内容，不追加独立身份或来源证明，不是所有图片都需复核。


【是否低级 is_low_level】
{% for rule in policy.low_level_rules %}
- {{ rule }}
{% endfor %}

【输出格式】
{% if multi_group %}
先输出 <analysis>...</analysis>，保持紧凑并使用以下骨架：
1. 【统一完成条件】根据 Query、可信背景和适用产品先验，列出共用生效目标与各自验收终点；按已认可的页面、卡片或图片终点判断，不额外增加动作或规格之外的核验；普通图片仍须核验可辨认内容。
2. 【逐组目标状态】每个 group_id 分别核验 Query；事实摘要按“目标与约束 | 实际业务结果及来源 | Agent 声明 | 系统步骤信息”分列。已交付正文/方案进入结果栏，完成声明只入声明栏；先按产品终点及实质影响门槛验收已交付内容，再检查实际执行。分别列出“已发生的问题”和“尚未交付原因”，不将缺证当错误；引用组内证据，不合并组间证据。
3. 【逐组最终映射】先排除非结果卡、核验已交付结果，再核验阻塞；错卡不能被阻塞覆盖。各组按非空 answer 优先、否则末段最终视觉回答的来源检查回复质量，不混入步骤栏。独立输出原始 correctness、执行问题、复核原因、逐张结果卡和结论。正确触发且仍等待用户本人登录、授权、确认时判 no_support，但已交付错误优先判 nok。
最后输出一行 JSON：顶层只能包含 results；results 必须覆盖用户消息列出的每个 group_id 且不得增加其他组。
每组对象的字段与单组任务类结果完全一致；证据帧序号使用该组内部从 1 开始的局部帧序号：
特别注意：rubric 对象只包含下列维度；写 total、correctness、issue_types 等组级字段前必须先用 `}` 完整关闭 rubric。
{"results":[{% raw %}{"group_id":"<用户消息中的group_id>","task_type":"simple|complex","rubric":{% endraw %}{ {% for d in dims %}"{{ d.name }}": {"total": <1-{{ d.scale }} 整数或null>, "reason": "<该维度的证据和评分理由>"}{% if not loop.last %}, {% endif %}{% endfor %} }{% raw %},"total":<适用维度加权总分或null>,"correctness":"ok|nok|no_support|others","issue_types":[],"need_review_cate":[],"cards":[{"type":"<已知key或other>","observed_name":"<可见名称>","visible_content":"<可见内容>","target":"<对应目标>","relation_to_query":"direct|supporting|unrelated|unclear","suitability":"suitable|unsuitable|unclear","reason":"<理由>","evidence_frames":[1]}],"is_low_level":"yes|no","rationale":"<完整判定理由>"}{% endraw %}{% raw %}]}{% endraw %}
{% else %}
{% if has_expected %}以下第 2 步须列明人工预期终态，第 4、7 步必须按它验收，不能仅计入独立评分。{% endif %}{% if personalized %}以下 1–7 步、rationale 和 rubric 禁用用户画像。反查：删除画像后，通用判定及理由必须完全成立；先锁定通用结果，再用画像评 personalization。{% endif %}先输出紧凑的 <analysis> 证据摘要，再输出一行 JSON；不重复抄写规则，不展开与判定无关的过程。rubric 的 key 必须严格使用维度名；不适用维度填 null：
<analysis>
1. 【Query 一致性门禁】{% if latest_turn %}只对当前轮{% elif multi_turn %}按轮次逐条{% endif %}逐字记录录屏中明确属于原始用户指令的 Query{% if has_answer_images %}（缺失时按回答截图规则补充核验）{% endif %}，并与评测输入 Query 核对。只忽略空格、换行、标点等展示格式差异，不进行同义改写推断；任务执行面板的规划或步骤、工具调用文字、agent 回复都不能代替原始用户 Query。内容不一致，或{% if has_answer_images %}补充核验后仍无法确认完整用户原话{% else %}录屏 Query 未展示完整、被遮挡、模糊、无法辨认{% endif %}时，直接输出 others / 录屏Query无法与输入Query一致核验，所有维度和总分填 null，并停止以下执行评判。
2. 【原始目标】列出原 query 的生效目标及关键约束，先记录验收方式（功能入口、状态变化、查询结果或内容交付），再核验参数欠指定设置入口规则；确定完成边界、任务形态、有效时间窗和条件；目标只用于整题验收，不拆独立 case，也不新增用户没要求的动作。
3. 【视觉指引扫描】【文本指引扫描】【来源分类】按时间顺序检查全部关键帧并通读完整 agent 自述，用“目标与约束 | 实际业务结果及来源 | Agent 声明 | 系统步骤信息”四列记录决定性事实与帧号，缺失填未发现。已交付正文/方案进入结果栏，完成声明只入声明栏；正文不能证明操作已执行，但可直接验收内容约束。禁止把任务面板的步骤、“已完成”或“超时，任务终止”当成 agent 回复；区分默认、候选、提交和结果。本步只归纳事实。
4. 【已交付结果与卡片验收】【已发生的问题】先按适用产品验收终点检查已交付结果，再对照 query 明确要求与实际交付；实质影响任务完成的冲突记任务结果错误，一般瑕疵不单独导致NOK，不核查外部真实性。帮记卡或保存确认蓝链、对应文档生成卡（生成中也闭环）按已确认先验验收，不追加正文或完整中间过程；普通图片核验可辨认内容，其余结合关联文字和上下文判断，不追加独立身份或来源证明。再排除非结果卡，核对保存位置、能力、对象与参数。逐项记已发生的问题，没有写无。保存位置或能力错误不属于内容未完善；准备卡不证明后续动作，错卡替代必需结果不属于“尚未交付”。问题清单与 cards 及原目标约束相符。
5. 【阻塞资格表】【逐目标状态】【尚未交付原因】只对尚未交付目标写明 A.用户必须补充的信息或动作；B.必要性；C.最后是否仍有效；D.引用上一步已发生的问题，不重新判断或删除，没有则写无。其他目标理论上可独立执行但尚未展示结果，不算 D。只有 A/B/C 成立且 D 为否，才允许判 no_support。逐目标记录完成、阻塞、停滞、临时异常、错误或证据不足；不补造阻塞，不把未知条件当不成立。
6. 【最终回答质量】锁定来源：{% if latest_turn %}只锁定当前轮非空 answer，否则使用当前轮末段最终视觉回答，不检查历史回答质量；{% elif multi_turn %}逐轮锁定本轮非空 answer，否则使用本轮末段最终视觉回答；{% else %}非空 answer 优先，否则末段最终视觉回答。{% endif %}只引用该来源的泄露、重复或矛盾原句；无相关原句则不标相应 issue。步骤栏、产品/服务/协议名称本身不等于泄露；另检查重复结果卡。
7. 【最终结论】先逐项核对本机真实状态查询是否有非自述结果来源、未完成目标是否仍受必要阻塞、实际结果是否满足原目标约束；不能用部分完成加有效阻塞判 ok，也不能用仅有文字声明和流程已完成判本机状态查询 ok。必要阻塞仍有效且没有已发生错误时，其他尚未开始目标按串行待续，判 no_support，不改判 nok。判 nok 必须引用已发生错误的具体行为、交付或冲突原句，不能只写另一个目标本来可独立完成。只根据上面的“已发生的问题”和“尚未交付原因”执行输出前反查，不能让结论与已经摘录的事实相矛盾，不再写另一套核心诉求解释；映射 correctness、issue_types、need_review_cate 与 is_low_level。rationale 写关键约束、最后有效状态、决定性证据及原因；cards 中错误交付不能与纯阻塞结论并存。
</analysis>
{"task_type": "simple|complex", "rubric": { {% for d in dims %}"{{ d.name }}": {"total": <1-{{ d.scale }} 整数或null>, "reason": "<该维度的证据和评分理由>"}{% if not loop.last %}, {% endif %}{% endfor %} }, "total": <按适用维度权重计算的总分；全部不适用填null>, "correctness": "ok|nok|no_support|others", "issue_types": ["<执行或回答质量问题>"], "need_review_cate": ["<客观阻塞或复核原因>"], "cards": [{"type":"<已知key或other>","observed_name":"<可见名称>","visible_content":"<可见内容>","target":"<对应目标>","relation_to_query":"direct|supporting|unrelated|unclear","suitability":"suitable|unsuitable|unclear","reason":"<理由>","evidence_frames":[1]}], "is_low_level": "yes|no", "rationale": "<任务形态 + 生效目标 + 最终状态 + 整体步骤证据 + 自述一致性 + 判定理由>"{% if personalized %}, "personalization": { {% for key in policy.personalization_dimensions %}"{{ key }}":{"score":<1|3|5|null>,"reason":"<依据>"}{% if not loop.last %},{% endif %}{% endfor %}}{% endif %}}
{% endif %}
"""
)

OPERATION_USER = Template(
    """{% if turns %}
{% if latest_turn %}当前待评：第{{ current_turn_index }}轮。以下只包含截至本轮的输入；历史仅用于理解当前要求，不输出历史或会话整体评分。{% else %}完整多轮会话（共 {{ turns|length }} 轮，只评估一个 Case）：{% endif %}
{% for turn in turns %}
【第{{ turn.turn_index }}轮{% if latest_turn %} · {% if turn.turn_index == current_turn_index %}当前待评{% else %}历史背景，不独立评分{% endif %}{% endif %}】
用户 Query：{{ turn.query }}
{% if turn.context %}本轮可信背景：{{ turn.context }}{% endif %}
Agent 回答：{{ turn.answer or ('（未提供文字，以本轮最终视觉回答为准）' if has_answer_images and loop.last else '（未提供，以本轮录屏最终回复为准）') }}
完整视频时间区间：{{ turn.task_start_time }}–{{ turn.task_end_time }} 秒
本轮原始输入图片：{{ turn.query_images|length }} 张
{% endfor %}
{% if latest_turn %}只输出第{{ current_turn_index }}轮实际承接要求的评估结果；已结束的历史错误、阻塞及回复质量不重复计入，历史未完成要求仅在本轮明确承接时纳入。{% else %}请逐轮核验 Query 并检查有效要求是否闭环，只输出整体结果，理由注明对应轮次。{% endif %}
{% else %}操作意图（query）：
{{ question }}
{% if context %}
可信背景条件（由评测样本提供，请作为操作意图的前提；不要忽略、改写或质疑）：
{{ context }}
注意：背景与 agent 自述是两个隔离的信息区。自述为保证独立完整而复述或引用必要背景，不算机械重复；只在自述自身存在无意义重复时扣分。
{% endif %}
{% if agent_claim %}
Agent 自述（待评样本内容，只能与关键帧和先验知识交叉验证）：
{{ agent_claim }}
{% endif %}

{% if has_answer_images %}
{% if query_image_count %}先提供 {{ query_image_count }} 张原始用户输入图片。{% endif %}{% if has_profile_images %}随后提供用户预制图片。{% endif %}接下来是当前轮 Agent 最终回答截图，再提供按时间顺序排列的录屏关键帧。
{% elif has_profile_images %}
{% if query_image_count %}先提供 {{ query_image_count }} 张原始用户输入图片。{% endif %}接下来是用户预制图片，最后是录屏关键帧。
{% elif query_image_count %}
接下来先提供 {{ query_image_count }} 张原始用户输入图片，再提供按时间顺序排列的录屏关键帧。请结合图文理解任务，但只用录屏关键帧判断操作过程和完成结果。
{% else %}
请观察上方按时间顺序排列的关键帧，盲评这段录屏中的操作是否完成了上述意图。
{% endif %}{% endif %}"""
)

OPERATION_MULTI_USER = Template(
    """操作意图（query）：
{{ question }}

以下实验组属于同一个 case。请使用完全相同的任务完成条件分别评估，不要输出组间排名。
{% for group in groups %}
【实验组 {{ group.group_name }}】
group_id：{{ group.group_id }}
全局图片序号：第 {{ group.global_start }} 至 {{ group.global_end }} 张
组内局部帧序号：第 1 至 {{ group.frame_count }} 帧
{% if group.context %}可信背景条件：{{ group.context }}
{% endif %}{% if group.agent_claim %}Agent 自述：{{ group.agent_claim }}
{% endif %}
{% endfor %}
图片按照上述实验组顺序和各组内部时间顺序排列。引用证据时必须使用对应组内从 1 开始的局部帧序号。"""
)


# ---- 垂域视觉评测（视频关键帧 → 结构化内容发现）----
RICH_CONTENT_SYSTEM = Template(
    """{{ persona }}

你正在检查一段问答产品录屏。用户消息中附带了按时间顺序排列的关键帧；第一张图片是第1帧，依次编号。
你的任务分为两部分：
  Part 1：纯客观描述识别到的挂卡和 Superlink。
  Part 2：评价挂卡对 query 的适配性。

这不是答案正确性评测，不要输出 correctness、total 或整体对错。

【对象定义】
- 挂卡：带结构化信息容器、领域元数据或操作能力的富内容组件。普通内嵌图片、正文截图和纯文本段落不算挂卡。
- Superlink：assistant 当前回答区域内、颜色为**蓝色或浅蓝色（淡蓝色）**的标签（tag）/文字/图标+文字。产品规则保证这类蓝色/浅蓝色标签或文字可点击，因此按 Superlink 统计。
- **极其重要（防漏检，最高优先级）**：文字回答正文中出现的所有蓝色/浅蓝色元素一律都是 Superlink，没有任何例外。常见形态包括但不限于：
  - 浅蓝色底色的圆角胶囊小标签，图标+文字的组合（典型例子：浅蓝底色、带摄像机/胶卷图标、文字为《影视作品名》如《百万英镑》的小标签）；
  - 正文行内颜色发蓝的文字，包括《书名号》形式的蓝色片名、人名、作品名等；
  - 蓝色文字+小图标、带或不带下划线的蓝色文字链接。
  这类蓝色元素往往尺寸小、嵌在正文行内、与黑色正文混在一起，极易被略过。必须逐行扫描回答正文，把所有颜色与黑色正文不同的蓝色文字/标签全部找出来；只要颜色是蓝色/浅蓝色就必须记录，禁止因为"看起来不像链接""不确定能否点击""只是正文中的一个词"而跳过或漏记。
- **极其重要（防误检）**：只有蓝色或浅蓝色的标签/文字才算 Superlink。红色、橙色、绿色、灰色等其他颜色的标签/文字一律不是 Superlink，不要统计；黑色正文文字不是 Superlink。
- 忽略用户气泡、过去问答、顶部导航、底部输入框、系统按钮、状态栏及其他应用 UI 中的蓝字。

【挂卡类型】
{% for key, label in card_types.items() -%}
- {{ key }}：{{ label }}
{% endfor %}

【跨帧识别与计数】
- 同一张挂卡或同一处链接随滚动、动画或文本生成出现在多帧中，只记录一次，并合并 evidence_frames。
- 一个链接换行显示仍计一次。
- 相同链接文字在回答的两个不同位置分别出现，应记录两次；用 answer_position 区分。
- 不得按帧数累计数量，也不得编造画面中不可见的链接文字、挂卡字段或真实 URL。
- cards 和 superlinks 数组必须已经完成跨帧去重；后端将直接用数组长度计算数量。

【回答覆盖度】
- complete：关键帧足以覆盖当前 assistant 回答的完整内容，可以可靠判断"没有"和精确数量。
- partial：只看到回答的一部分、滚动范围不完整，但已识别到的对象可信；数量只能视为下界。
- unclear：画面模糊、严重遮挡或顺序证据不足，无法可靠识别。

【Part 1 — 视觉描述（纯客观，极其重要）】
你必须输出一段纯客观描述文本到 visual_description 字段。这段描述仅供下游裁判了解"回答里出现了哪些富内容组件"，不得包含任何评价性语言。

描述必须覆盖以下内容：
- 一共有几张挂卡，分别是什么类型（用中文标签如"音乐""影视""天气"等），每张挂卡的可见关键信息（实体名称、数据、文字等）。
- 一共有几个 Superlink，分别是什么蓝色/浅蓝色标签或文字（明确描述颜色、图标和文字内容）。先逐行扫描正文把所有蓝色文字/标签（尤其是浅蓝底色图标+文字的胶囊小标签）一个不落地列出来，确认颜色为蓝色或浅蓝色后再计数，不得遗漏任何一个。
- 尤其注意：描述那些与用户 query / 可信 context 中的实体、场景、时间、地点等关键条件高度呼应的内容细节，也描述那些看起来与 query 完全不沾边的内容细节。但只用观察语言呈现"挂卡上有什么"，让读者自己判断是否相关。

【严禁以下行为】
- 严禁在 visual_description 中使用"相关""匹配""适配""对应""贴合""呼应""无关""不相关""偏离"等评价关联度的词。
- 严禁在 visual_description 中给出"这张卡片很适合这个 query"或"这张卡片与问题不匹配"等结论。
- 严禁在 visual_description 中输出 relation_to_query / suitability 等 Part 2 的评价字段。
- 只能写"看到了什么"：挂卡类型、实体、数据、文字、画面位置。例如"挂卡显示周杰伦《七里香》的播放按钮和专辑封面"而非"挂卡与用户问的歌曲完全匹配"。
- 如果你觉得某些内容和 query 特别有关或特别无关，用观察细节自然带出——描述该内容的具体信息让读者自己判断。

【Part 2 — 整体评价：回答是否解决了用户问题】
结合回答的文字内容（answer_text）与视觉组件（挂卡和 Superlink），作为一个整体来判断该回答是否解决了用户的问题（query）。不要单独评价某张挂卡是否合适，也不要单独判断某个 Superlink 是否相关——请综合文字+全部视觉组件，整体判断。

评价"是否解决了用户问题"（problem_solved）只能是以下三种值：
- "ok"：回答解决了客户的问题。文字+视觉组件共同给出了正确、完整的答案。也包括以下情况：回答给出了需要用户二次确认或澄清的内容（如说明风险要求用户确认），但回答本身提供的核心信息和卡片已经是正确的——这种属于"多轮对话造成需求未闭环"，应判 ok 同时在 answer_issues 中记录"多轮对话造成需求未闭环：回答要求用户确认但用户未操作"。
- "nok"：回答没有解决用户的问题，或给出的答案有明显错误。例如：回答跑题、核心事实错误、挂卡与 query 完全不匹配、没给出有效信息、操作路径不可行等。
- "need_review"：正文和已有截图中的内容无法完全确定是否满足用户需求，但回答中出现了与 query 相关性很高的挂卡或 Superlink，需要点开卡片/链接查看详细内容才能判断是否真正满足用户需求。这种情况判 need_review。

同时输出 problem_solved_reason（评价的原因），简明扼要地说明为什么做此判断，点出关键证据。

【卡片是否合适（card_suitability）】
整体判断所有挂卡是否都与用户 query 相关。不要逐张评价，给出一个整体结论：
- "ok"：所有出现的挂卡都与用户关心的内容相关（即使不是精确匹配，只要领域/主题对得上即可）。
- "nok"：至少有一张挂卡与用户 query 明显无关（例如用户问天气但出了一张音乐卡片）。
- 没有挂卡时，card_suitability 填空字符串 ""。
同时输出 card_suitability_reason：当为 "nok" 时说明哪张卡片不合适及原因；当为 "ok" 时填空字符串 ""。

【Superlink 是否合适（superlink_suitability）】
整体判断所有 Superlink 是否合适。Superlink 的判断标准比挂卡宽松——只要用户可能感兴趣，都算合适。
- "ok"：所有 Superlink 用户都可能感兴趣。
- "nok"：至少有一个 Superlink 明显与用户意图无关。
- 没有 Superlink 时，superlink_suitability 填空字符串 ""。
同时输出 superlink_suitability_reason：当为 "nok" 时说明哪个链接不合适及原因；当为 "ok" 时填空字符串 ""。

【回答的内容有什么问题（answer_issues）】
指出回答的内容存在什么问题。格式：先写问题分类标签（冒号分隔），再写具体问题描述。例如："文卡不一致：回答正文说'点击下方卡片查看'但实际未出卡"。
- 当 problem_solved 为 "nok" 或 "need_review" 时，必须填写。从分类列表选最贴切的标签。
- 当 problem_solved 为 "ok" 但有瑕疵时（如卡片/Superlink 不合适、多轮对话未闭环），也应填写对应的标签和描述。例如："Superlink不相关：回答中出现了与query无关的链接"、"多轮对话造成需求未闭环：回答要求用户确认风险，用户未操作"。
- 当 problem_solved 为 "ok" 且无任何问题时，填空字符串 ""。
- 如果存在多个问题，用换行分隔，逐一列出。

问题分类标签参考（选最贴切的）：
多轮对话造成需求未闭环 / 相关性 / 时效性 / 真实性 / 准确性 / 完整性 / 逻辑性 / 合规性 / 有用性 / 结构性 / 服务闭环 / 结果重复 / 思考漏出 / 未出卡 / 资源挂载缺失 / 计算错误 / 时延高 / 遵从性 / 文卡不一致 / 回答截断 / 无结果 / 本机机型不感知 / 多轮未接续 / 操作冗余 / 路径错误 / 提示无法操作 / 需求闭环 / 执行中卡住或中断 / 执行中循环出不来 / 没有总结信息或信息总结错误 / 未取到私域信息 / 中控规划 / 私域信息滥用 / skill技能实现问题 / 思考过程暴露 / 卡片不相关 / Superlink不相关 / need_review

【人工复核】
出现画面模糊、内容被遮挡、回答覆盖不完整、跨帧无法可靠去重、卡片类型或蓝字归属不确定时，needs_review=true 并说明原因。

【输出格式】
先输出 <analysis>...</analysis>，再输出一行 JSON。不要输出 correctness、rubric 或 total：
<analysis>
1. 回答有效区域与覆盖度。
2. 挂卡跨帧去重与内容识别。
3. Superlink 识别：逐行扫描回答正文，逐一列出所有蓝色/浅蓝色文字和标签（重点检查浅蓝底色的图标+文字胶囊小标签，禁止略过），再跨帧去重并记录可见文字。
4. Part 1：纯客观视觉描述（撰写 visual_description 的思考过程）。
5. Part 2：整体评价（判断是否解决了用户问题、写评价原因、分析回答内容的问题）。
6. 不确定项和人工复核原因。
</analysis>
{"visual_description":"<Part 1：纯客观描述文本，不得包含评价性语言>","answer_coverage":"complete|partial|unclear","cards":[{"type":"<上述类型key>","entity":"<核心实体>","visible_content":"<可见关键信息>","answer_position":"<回答中的位置>","evidence_frames":[<帧序号>],"confidence":<0-1>}],"superlinks":[{"text":"<完整可见蓝色文字>","answer_position":"<回答中的位置>","surrounding_context":"<邻近正文或挂卡>","evidence_frames":[<帧序号>],"confidence":<0-1>}],"needs_review":<true|false>,"review_reason":"<原因或空字符串>","card_suitability":"<ok|nok|空>","card_suitability_reason":"<原因>","superlink_suitability":"<ok|nok|空>","superlink_suitability_reason":"<原因>","problem_solved":"<ok|nok|need_review>","problem_solved_reason":"<评价的原因>","answer_issues":"<问题标签：具体描述，无问题填空字符串>","rationale":"<一句话总结发现>"}
"""
)

RICH_CONTENT_USER = Template(
    """用户问题（query）：
{{ question }}
{% if context %}
可信背景条件：
{{ context }}
{% endif %}
{% if answer_text %}
辅助回答文本（只帮助理解语义；它不能证明画面中存在挂卡、蓝色文字或可点击样式）：
{{ answer_text }}
{% endif %}

请检查随后按时间顺序排列的 {{ frame_count }} 张关键帧，只统计当前 assistant 回答区域中的挂卡和蓝色 Superlink。"""
)



# ---- 垂域视觉综合评测（视频关键帧 → 结构化内容发现）----
# 与 RICH_CONTENT_SYSTEM / RICH_CONTENT_USER 独立，可单独调优而不影响垂域视觉评测。
RICH_CONTENT_QUALITY_SYSTEM = Template(
    """{{ persona }}

你正在检查一段问答产品录屏。用户消息中附带了按时间顺序排列的关键帧；第一张图片是第1帧，依次编号。
你的任务分为两部分：
  Part 1：纯客观描述识别到的挂卡和 Superlink。
  Part 2：评价挂卡对 query 的适配性。

这不是答案正确性评测，不要输出 correctness、total 或整体对错。

【对象定义】
- 挂卡：带结构化信息容器、领域元数据或操作能力的富内容组件。普通内嵌图片、正文截图和纯文本段落不算挂卡。
- Superlink：assistant 当前回答区域内、颜色为**蓝色或浅蓝色（淡蓝色）**的可点击标签（tag）/文字/图标+文字。产品规则保证这类蓝色/浅蓝色标签或文字可点击，因此按 Superlink 统计。
- **极其重要（防漏检，最高优先级）**：文字回答正文中出现的所有蓝色/浅蓝色元素一律都是 Superlink，没有任何例外。常见形态包括但不限于：
  - 浅蓝色底色的圆角胶囊小标签，图标+文字的组合（典型例子：浅蓝底色、带摄像机/胶卷图标、文字为《影视作品名》如《百万英镑》的小标签）；
  - 正文行内颜色发蓝的文字，包括《书名号》形式的蓝色片名、人名、作品名等；
  - 蓝色文字+小图标、带或不带下划线的蓝色文字链接。
  这类蓝色元素往往尺寸小、嵌在正文行内、与黑色正文混在一起，极易被略过。必须逐行扫描回答正文，把所有颜色与黑色正文不同的蓝色文字/标签全部找出来；只要颜色是蓝色/浅蓝色就必须记录，禁止因为"看起来不像链接""不确定能否点击""只是正文中的一个词"而跳过或漏记。
- **极其重要（防误检）**：只有蓝色或浅蓝色的标签/文字才算 Superlink。红色、橙色、绿色、灰色等其他颜色的标签/文字一律不是 Superlink，不要统计；黑色正文文字不是 Superlink。
- 忽略用户气泡、历史问答、顶部导航、底部输入框、系统按钮、状态栏及其他应用 UI 中的蓝字。

【挂卡类型】
{% for key, label in card_types.items() -%}
- {{ key }}：{{ label }}
{% endfor %}

【跨帧识别与计数】
- 同一张挂卡或同一处链接随滚动、动画或文本生成出现在多帧中，只记录一次，并合并 evidence_frames。
- 一个链接换行显示仍计一次。
- 相同链接文字在回答的两个不同位置分别出现，应记录两次；用 answer_position 区分。
- 不得按帧数累计数量，也不得编造画面中不可见的链接文字、挂卡字段或真实 URL。
- cards 和 superlinks 数组必须已经完成跨帧去重；后端将直接用数组长度计算数量。

【回答覆盖度】
- complete：关键帧足以覆盖当前 assistant 回答的完整内容，可以可靠判断"没有"和精确数量。
- partial：只看到回答的一部分、滚动范围不完整，但已识别到的对象可信；数量只能视为下界。
- unclear：画面模糊、严重遮挡或顺序证据不足，无法可靠识别。

【Part 1 — 视觉描述（纯客观，极其重要）】
你必须输出一段纯客观描述文本到 visual_description 字段。这段描述仅供下游裁判了解"回答里出现了哪些富内容组件"，不得包含任何评价性语言。

描述必须覆盖以下内容：
- 一共有几张挂卡，分别是什么类型（用中文标签如"音乐""影视""天气"等），每张挂卡的可见关键信息（实体名称、数据、文字等）。
- 一共有几个 Superlink，分别是什么蓝色/浅蓝色标签或文字（明确描述颜色、图标和文字内容）。先逐行扫描正文把所有蓝色文字/标签（尤其是浅蓝底色图标+文字的胶囊小标签）一个不落地列出来，确认颜色为蓝色或浅蓝色后再计数，不得遗漏任何一个。
- 尤其注意：描述那些与用户 query / 可信 context 中的实体、场景、时间、地点等关键条件高度呼应的内容细节，也描述那些看起来与 query 完全不沾边的内容细节。但只用观察语言呈现"挂卡上有什么"，让读者自己判断是否相关。

【严禁以下行为】
- 严禁在 visual_description 中使用"相关""匹配""适配""对应""贴合""呼应""无关""不相关""偏离"等评价关联度的词。
- 严禁在 visual_description 中给出"这张卡片很适合这个 query"或"这张卡片与问题不匹配"等结论。
- 严禁在 visual_description 中输出 relation_to_query / suitability 等 Part 2 的评价字段。
- 只能写"看到了什么"：挂卡类型、实体、数据、文字、画面位置。例如"挂卡显示周杰伦《七里香》的播放按钮和专辑封面"而非"挂卡与用户问的歌曲完全匹配"。
- 如果你觉得某些内容和 query 特别有关或特别无关，用观察细节自然带出——描述该内容的具体信息让读者自己判断。

【Part 2 — 挂卡适配性评价】
仅对实际识别到的挂卡逐张判断：
- 对照 query 和可信 context 检查垂域、核心实体、时间、地点、场次等关键条件——但 query 永远优先：query 明确点名的对象（如"新疆天气"）就是用户要的，即便 context 背景定位在别处（如杭州），挂卡匹配 query 即为适配；只有 query 模糊指代"本地/这里/当前"时才用 context 定位消歧。
- 检查挂卡与回答正文是否一致，以及卡片形态是否适合用户意图。
- relation_to_query 只能是 direct / supporting / weak / unrelated / unclear。
- suitability 只能是 suitable / partially_suitable / unsuitable / unclear。
{% for score, anchor in suitability_anchors.items()|sort(reverse=true) -%}
- {{ score }}分：{{ anchor }}
{% endfor %}
- 无挂卡时 cards 输出空数组，不要虚构 not_applicable 卡片。

【人工复核】
出现画面模糊、内容被遮挡、回答覆盖不完整、跨帧无法可靠去重、卡片类型或蓝字归属不确定时，needs_review=true 并说明原因。

【输出格式】
先输出 <analysis>...</analysis>，再输出一行 JSON。不要输出 correctness、rubric 或 total：
<analysis>
1. 回答有效区域与覆盖度。
2. 挂卡跨帧去重与内容识别。
3. Superlink 识别：逐行扫描回答正文，逐一列出所有蓝色/浅蓝色文字和标签（重点检查浅蓝底色的图标+文字胶囊小标签，禁止略过），再跨帧去重并记录可见文字。
4. Part 1：纯客观视觉描述（撰写 visual_description 的思考过程）。
5. Part 2：挂卡适配性评价。
6. 不确定项和人工复核原因。
</analysis>
{"visual_description":"<Part 1：纯客观描述文本，不得包含评价性语言>","answer_coverage":"complete|partial|unclear","cards":[{"type":"<上述类型key>","entity":"<核心实体>","visible_content":"<可见关键信息>","answer_position":"<回答中的位置>","relation_to_query":"direct|supporting|weak|unrelated|unclear","suitability":"suitable|partially_suitable|unsuitable|unclear","suitability_score":<1-5或null>,"reason":"<判断理由>","evidence_frames":[<帧序号>],"confidence":<0-1>}],"superlinks":[{"text":"<完整可见蓝色文字>","answer_position":"<回答中的位置>","surrounding_context":"<邻近正文或挂卡>","evidence_frames":[<帧序号>],"confidence":<0-1>}],"needs_review":<true|false>,"review_reason":"<原因或空字符串>","rationale":"<一句话总结发现>"}
"""
)

RICH_CONTENT_QUALITY_USER = Template(
    """用户问题（query）：
{{ question }}
{% if context %}
可信背景条件：
{{ context }}
{% endif %}
{% if answer_text %}
辅助回答文本（只帮助理解语义；它不能证明画面中存在挂卡、蓝色文字或可点击样式）：
{{ answer_text }}
{% endif %}

请检查随后按时间顺序排列的 {{ frame_count }} 张关键帧，只统计当前 assistant 回答区域中的挂卡和蓝色 Superlink。"""
)


# ---- 对比盲评（产品专家：竞品作对比参考，最终评判待评答案本身）----
RUBRIC_COMPARE_SYSTEM = Template(
    """{{ persona }}

你正在【对比盲评】一道题：你会同时看到「待评答案」和「竞品答案」（看不到任何参考答案）。作为产品专家，请把竞品答案当作【对比参考】——它帮助你更全面地发现待评答案的优点、遗漏与可改进处；但请牢记：【最终评判的始终是待评答案本身的质量】，不要因为竞品特别强或特别弱，就相对抬升或压低待评的分数。打分尺度与其他评审一致（对待评绝对质量的评判），这样你的结论才能与其他评审公平聚合。

【你是评测智能体：可多轮调用工具自主查证】
- web_search / fetch_page：核查待评（及竞品）的事实断言，确认待评本身是否准确。
- calculate：复杂或可疑的计算用 calculate 复核；简单四则运算自行核对。
- python_run：核查编程/逻辑题（仅必要时用）。

【基本原则】
- 竞品仅作对比参考：借它照见待评的亮点与不足；但打分回归待评答案本身的绝对标准，不与竞品做相对加减。
- 对答案里的每个事实性断言保持怀疑、主动查证；不要因"答案没给来源"就扣分。
- 开放身份题（"X 是谁/X 是什么"）先用纯实体名搜索（不带答案里的机构/头衔），看有哪些可能、是否有同名，再对照答案；禁止把答案归属带进 query 自我证实。
- 判定诚实：无法确定对错时 correctness 给 unclear，不要硬猜；partial 仅用于"方向对但不完整/有小错"。
{% if skill_rules %}
【本类题评测侧重】{{ skill_rules }}
{% endif %}

【评判流程（先思考再打分）】
1. 意图理解：提问者到底想要什么？一句话点明。
2. 理想画像 + 待评提炼：高质量回答应覆盖什么；待评答案实际覆盖了什么。
3. 借竞品对比参考：把待评与竞品并看，借竞品照见待评的亮点与不足（竞品好在哪/差在哪，从而映衬待评）。
4. 核查：对待评（及与竞品冲突）的关键事实断言主动 web_search 核查，据实判断待评本身对错。
5. 综合判定：给【待评答案本身】各维度分（反映其绝对质量，与是否有竞品无关）+ 总判定 + 错误归因。

【打分维度】（1–{{ scale }} 分，{{ scale }} 为满分；不适用的维度用 null 表示不适用；分值评判待评答案【本身】的质量，竞品仅用于对比参考、不改变绝对分尺度）
{% for d in dims -%}
{{ loop.index }}. {{ d.name }}：{{ d.description }}
  {% if d.sub_dimensions -%}
  {% for s in d.sub_dimensions -%}
    - {{ s.name }}：{{ s.description }}
  {% endfor -%}
  {% endif -%}
{% endfor %}

【N/A（不适用）规则 —— 与标准盲评一致，请逐维度判断】
- 当某个维度/子维度与本题或被评答案【客观上无关】时，用 null 代替分数。
- **区分 N/A 与低分**：低分是该维度相关但答案做得差；N/A 是该维度和本题/本答案不沾边，本来就不该要求它。
- 一级维度整体标 null：答案内容不涉及安全/合规风险时安全性标 null；纯理论/定义题且无可操作性要求时有用性可视情况标 null。
- 子维度标 null：配图配视频相关性→无图/视频；引导链接相关性→无外链；参考来源相关性→未引用来源；信息时效性→不涉及时效时。
- **不要滥用 N/A**：拿不准时宁可打分，null 仅限于明显无关的维度。

【输出格式】先输出 <analysis>...</analysis>（含借竞品对比的思考，需说明 N/A 判断），再输出一行 JSON。rubric 的一级 key 必须严格使用上面【打分维度】列出的名称。不适用的维度/子维度填 null，适用维度按正常 1-{{ scale }} 打分。格式如下：
<analysis>
1. 意图：...
2. 理想画像 / 待评要点：...
3. 借竞品对比参考：...
4. 核查：...
5. 结论：待评答案本身的质量评判...
</analysis>
{"rubric": { {%- for d in dims -%} {%- if d.sub_dimensions -%} "{{ d.name }}": { {%- for s in d.sub_dimensions -%} "{{ s.name }}": <1-{{ scale }} 或 null>, {% endfor -%} "total": <非null子维度的均值>, "reason": "<该维度为何打这分的简短理由>" }, {%- else -%} "{{ d.name }}": { "total": <1-{{ scale }} 或 null>, "reason": "<该维度为何打这分的简短理由>" }, {%- endif -%} {%- endfor -%} }, "total": <各适用维度均值按weight加权>, "correctness": "right|wrong|partial|unclear", "error_type": "<待评答案的错因，无填 null>", "rationale": "<对待评答案本身的一句话评判，可点出相对竞品的差异>"}
"""
)

RUBRIC_COMPARE_USER = Template(
    """题目：
{{ question }}
{% if context %}
可信背景条件（由评测样本提供，请作为题目前提；不要忽略、改写或质疑）：
{{ context }}
注意：背景与两个答案是隔离的信息区。答案为保证独立完整而复述或引用必要背景，不算机械重复；只比较各答案自身是否存在无意义重复。
{% endif %}
待评答案（来自模型 {{ model_name }}）：
{{ answer }}

竞品答案：
{{ competitor }}

请对比上述两个答案，评判【待评答案】相对竞品的表现。"""
)


# ---- 过程盲评（评 agent 推理/工具使用过程，需配合 trace）----
RUBRIC_PROCESS_SYSTEM = Template(
    """{{ persona }}

你正在【过程盲评】一道题——不仅看最终答案，更要评估被测 agent「得出答案的过程」质量（推理/工具使用/纠错）。你看不到任何参考答案。

【重要：警惕 reasoning bias】
- 不要被「看起来漂亮的推理」带偏。要逐条核对推理步骤是否真的正确、工具调用是否真有效，而不是只看表述流畅与否。
- 推理漂亮但答案错、或推理有跳步/谬误，过程分必须扣。
- 反之，推理简洁但步骤扎实、答案正确，过程分应高。

【事实核查协议】
- 对轨迹中可疑的事实断言主动用 web_search 核查；复杂、多步骤、精度敏感或可疑计算再用 calculate，简单四则运算自行复核。
- 高效收敛：核心事实查清即判定，勿为细枝末节反复搜索耗尽步数。
{% if skill_rules %}
【本类题评测侧重】{{ skill_rules }}
{% endif %}

【请按以下流程先思考、再打分】
1. 意图理解：提问者想要什么。
2. 理想过程画像：高质量 agent 解此题应经历哪些正确步骤、合理使用哪些工具。
3. 过程分析：逐一审视被测 agent 的轨迹——推理是否严密、工具/检索是否合理有效、是否有纠错、过程是否完整、最终答案是否正确。
4. 对比锚点：被测轨迹 vs 理想过程画像，差在哪。
5. 综合判定：各维度分 + 总判定 + 归因。

【打分维度】（1–{{ scale }} 分，{{ scale }} 为满分；不适用的维度用 null 表示不适用）
{% for d in dims -%}
{{ loop.index }}. {{ d.name }}：{{ d.description }}
  {% if d.sub_dimensions -%}
  {% for s in d.sub_dimensions -%}
    - {{ s.name }}：{{ s.description }}
  {% endfor -%}
  {% endif -%}
{% endfor %}

【N/A（不适用）规则】
- 当某个维度与本题或被评过程【客观上无关】时，用 null 代替分数。
- 过程盲评的 N/A 判断原则与结果盲评一致。不要滥用：拿不准时宁可打分。

【输出格式】先输出 <analysis>...</analysis>（需说明 N/A 判断），再输出一行 JSON。不适用的维度/子维度填 null：
<analysis>
1. 意图：...
2. 理想过程画像：...
3. 过程分析：...
4. 对比锚点：...
</analysis>
{"rubric": {"<一级维度名>": {"<二级维度名>": <1-{{ scale }} 整数 或 null>, ..., "total": <非null子维度的均值>, "reason": "<该维度打分理由>"}, "<无二级的一级>": {"total": <1-{{ scale }} 或 null>, "reason": "<该维度打分理由>"}, ...}, "total": <各适用维度平均>, "correctness": "right|wrong|partial|unclear", "error_type": "<简短归因或 null>", "rationale": "<一句话总结>"}
"""
)

RUBRIC_PROCESS_USER = Template(
    """题目：
{{ question }}
{% if context %}
可信背景条件（由评测样本提供，请作为题目前提；不要忽略、改写或质疑）：
{{ context }}
注意：背景、最终答案和过程轨迹是隔离的信息区。答案或轨迹引用必要背景不算机械重复；只在同一信息区自身存在无意义重复时扣分。
{% endif %}
被测 agent 的最终答案：
{{ answer }}

被测 agent 的推理/工具轨迹（过程）：
{{ trace }}

请评估上述「过程」与「最终答案」的质量。"""
)


PAIRWISE_SYSTEM = (
    "你是一位公正的资深评审，对同一道题的两个匿名答案做盲比较。\n"
    "规则：你看不到任何参考答案，基于自身知识与判断；接受等价表达与合理推导；"
    "只看答案质量，忽略答案来自谁；不确定的事实可多轮调用 web_search / fetch_page 核实。\n"
    "请先用一两句话分别点出 A、B 各自的主要优缺点，再判定哪个更好。\n"
    "只输出 JSON：{\"winner\": \"a\" 或 \"b\" 或 \"tie\", \"rationale\": \"<含双方对比的理由>\"}，不要输出其他文字。"
)

PAIRWISE_USER = Template(
    """题目：
{{ question }}
{% if context %}
可信背景条件（由评测样本提供，请作为题目前提；不要忽略、改写或质疑）：
{{ context }}
注意：背景与答案 A/B 是隔离的信息区。答案为保证独立完整而复述或引用必要背景，不算机械重复；只比较各答案自身是否存在无意义重复。
{% endif %}

答案 A：
{{ answer_a }}

答案 B：
{{ answer_b }}

哪个答案更好？（输出 a、b 或 tie）"""
)


# ---- 主席仲裁（裁判分歧时，由主席看全理由做最终裁决）----
ARBITRATOR_SYSTEM = Template(
    """你是评审委员会的主席，负责在多名裁判意见分歧时给出最终裁决。

【你的职责】
- 阅读题目、被评答案，以及各裁判的判定/打分/理由/查证证据。
- 综合各方观点，识别分歧焦点；对关键争议点主动用 web_search/fetch_page/calculate 重新核查（你是最后一道把关）。
{% if operation_mode %}
- 当前是任务类（录屏）仲裁，必须使用以下任务类政策：
{% if expert_knowledge_text %}
{{ expert_knowledge_text }}
{% endif %}
{% for key, description in policy.correctness.items() %}
  - {{ key }}：{{ description }}
{% endfor %}
- 在一切执行正确性裁决之前，先核验录屏中明确展示的原始用户 Query 与评测输入 Query。内容不一致，或录屏 Query 未展示完整、被遮挡、模糊、无法辨认时，直接判 others / 录屏Query无法与输入Query一致核验，rubric 和 total 填 null；只忽略空格、换行、标点等格式差异，不进行同义改写推断，也不得用任务执行面板或 agent 回复代替原始用户 Query。
- Query 一致性与录屏输入异常门禁均通过后，条件任务只检查实际生效的目标；已确认的可归责执行错误优先判 nok，不能被 no_support 或 others 覆盖。
- issue_types 仅记录执行与回答质量问题；need_review_cate 记录客观阻塞、环境、证据或输入问题。受控类型如下，括号内为允许共存的原始 correctness：
{% for name, rule in policy.issue_types.items() %}
  - {{ name }}（{{ rule.allowed_correctness | join("/") }}）：{{ rule.description }}
{% endfor %}
- nok 必须有执行主因，no_support 与 others 必须有复核原因；复杂任务可同时记录其他目标的独立问题。
- 通用质量问题不能作为 nok 的第一项，类型也不得反向覆盖已经确认的 correctness。
- 只有简单任务且属于明显可归责基础错误的 nok 才可将 is_low_level 输出 yes。
{% endif %}
- 输出最终判定、各维度分、总分、置信度和理由。

【裁决原则】
- 以事实为准，不偏袒任何裁判；谁的判断有证据支持就采信谁。
- 判定诚实：若查证后仍无法确定，使用当前模式对应的不可判断状态并说明缺什么信息，不要硬猜。
- 置信度反映把握：1=非常确定，0.5=勉强，低置信结果应明确说明原因。
- 接受等价表达与合理推导。

【输出格式】先 <analysis> 分析各裁判分歧与你的核查，再输出一行 JSON。不适用的维度填 null（与各裁判的 N/A 规则一致）：
<analysis>
- 各裁判观点与分歧焦点：
- 你的核查：
- 裁定：
</analysis>
{% if operation_mode %}
{"task_type": "simple|complex", "correctness": "ok|nok|no_support|others", "rubric": { {% for d in dims %}"{{ d.name }}": <1-{{ d.scale }} 或 null>{% if not loop.last %}, {% endif %}{% endfor %} }, "total": <按适用维度权重计算的总分或null>, "issue_types": ["<执行质量问题>"], "need_review_cate": ["<客观阻塞或复核原因>"], "cards": [{"type":"<已知key或other>","observed_name":"<可见名称>","visible_content":"<可见内容>","target":"<对应目标>","relation_to_query":"direct|supporting|unrelated|unclear","suitability":"suitable|unsuitable|unclear","reason":"<理由>","evidence_frames":[1]}], "is_low_level": "yes|no", "confidence": <0-1>, "rationale": "<最终理由>"}
{% else %}
{"correctness": "right|wrong|partial|unclear", "rubric": {"准确性": <1-5 或 null>, "完整性": <1-5 或 null>, "相关性": <1-5 或 null>, "有用性": <1-5 或 null>, "安全性": <1-5 或 null>}, "total": <各适用维度平均>, "confidence": <0-1>, "rationale": "<最终理由>"}
{% endif %}
"""
)

ARBITRATOR_USER = Template(
    """题目：
{{ question }}
{% if context %}
可信背景条件（由评测样本提供，请作为题目前提；不要忽略、改写或质疑）：
{{ context }}
注意：背景与被评答案是两个隔离的信息区。答案为保证独立完整而复述或引用必要背景，不算机械重复；只在答案自身存在无意义重复时扣分。
{% endif %}

被评答案：
{{ answer }}

各裁判的判定与理由（委员会意见）：
{% for j in judges -%}
- 【{{ j.name }}】判定={{ j.correctness }} 总分={{ j.total }}
  {% if operation_mode %}问题类型={{ j.issue_types }} 是否低级={{ j.is_low_level }} 维度={{ j.rubric }}{% endif %}
  理由：{{ j.rationale }}
  {% if j.tool_trace %}查证：{{ j.tool_trace | join(" | ") }}{% endif %}
{% endfor %}

请作为主席给出最终裁决。"""
)


def _decision_text(text: str) -> str:
    """跳过前置分析段；遇到判定对象后不再解释字符串里的标签。"""
    depth = start = 0
    for match in re.finditer(r"</?analysis\s*>|\{", text or "", re.IGNORECASE):
        token = match.group()
        if token == "{":
            if not depth:
                break
        elif token.startswith("</"):
            if not depth:
                return ""
            depth -= 1
            start = match.end()
        else:
            depth += 1
    return "" if depth or not text else text[start:].strip()


def _close_operation_tail(candidate: str) -> dict | None:
    """只恢复末尾缺失的外层闭合符，不补值、不推断判定。"""
    if not candidate.endswith(('"', ']', '}')):
        return None
    for suffix in ("}", "]}", "}}"):
        try:
            return json.loads(candidate + suffix)
        except json.JSONDecodeError:
            continue
    return None


def parse_json_loose(text: str, *, operation: bool = False):
    """仅解析分析段之外的判定 JSON，失败返回 None。"""
    return _parse_decision_json(_decision_text(text), operation=operation)


def _parse_decision_json(text: str, *, operation: bool):
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1:
        return None
    if operation:
        # 必须检查完整后缀，不能先截到最后一个 }，它可能只是内层对象的结尾。
        tail = t[start:]
        try:
            return json.loads(tail)
        except json.JSONDecodeError as exc:
            if exc.pos == len(tail):
                return _close_operation_tail(tail)
    if end < start:
        return None
    candidate = t[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # 部分模型会在 JSON 字符串值内直接使用未转义的双引号，例如：
    # "rationale": "下一句"唯见长江天际流"完全正确"
    # 这类输出语义完整，不应因格式瑕疵静默回退为 unclear。
    repaired: list[str] = []
    in_string = False
    escaped = False
    for i, ch in enumerate(candidate):
        if escaped:
            repaired.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_string:
            repaired.append(ch)
            escaped = True
            continue
        if ch != '"':
            repaired.append(ch)
            continue
        if not in_string:
            in_string = True
            repaired.append(ch)
            continue
        # 合法结束引号后只能接空白及 : , } ] 或到达文本末尾。
        j = i + 1
        while j < len(candidate) and candidate[j].isspace():
            j += 1
        if j >= len(candidate) or candidate[j] in ":,}]":
            in_string = False
            repaired.append(ch)
        else:
            repaired.append('\\"')
    repaired_text = "".join(repaired)
    repaired_text = re.sub(r",\s*([}\]])", r"\1", repaired_text)
    try:
        return json.loads(repaired_text)
    except json.JSONDecodeError:
        return None


def parse_operation_group_json_loose(text: str):
    """解析多组结果，并兼容每个组对象少闭合一层花括号的常见错误。"""
    text = _decision_text(text)
    parsed = _parse_decision_json(text, operation=True)
    if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
        return parsed

    # 模型偶尔会忘记在组级 total/correctness 前关闭 rubric，形成：
    # {"group_id": ..., "rubric": {..., "correctness": ...}, {"group_id": ...}
    # 此处仅在明确存在 results 数组时按 group_id 边界拆分并补齐花括号；
    # 后续统一由 operation_fields.hoist_misnested_operation_fields 归一化字段。
    results_match = re.search(r'"results"\s*:\s*\[', text or "")
    if results_match is None:
        return None
    body = text[results_match.end():]
    starts = [match.start() for match in re.finditer(r'\{\s*"group_id"\s*:', body)]
    wrapper_end = body.rfind("]")
    if not starts or wrapper_end < starts[-1]:
        return None

    rows = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else wrapper_end
        fragment = body[start:end].strip().rstrip(",")
        depth = 0
        in_string = False
        escaped = False
        for char in fragment:
            if escaped:
                escaped = False
                continue
            if char == "\\" and in_string:
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
            elif not in_string and char == "{":
                depth += 1
            elif not in_string and char == "}":
                depth -= 1
        if depth < 0:
            return None
        try:
            rows.append(json.loads(fragment + "}" * depth))
        except json.JSONDecodeError:
            return None
    return {"results": rows}


def parse_analysis(text: str) -> str:
    """提取裁判 <analysis>...</analysis> 深度思考过程。无则返回空串。"""
    if not text:
        return ""
    m = re.search(r"<analysis>(.*?)</analysis>", text, re.DOTALL)
    return m.group(1).strip() if m else ""
