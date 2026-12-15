# auto-eval-agent · 自动评估与优化建议 Agent

> 📖 **完整项目文档（推荐先读）**：[docs/项目文档.md](docs/项目文档.md) —— 详解盲评 agent loop、深度推演、事实核查协议、多裁判集成、成对比较、元评测等，看完即懂项目全貌。

版本留档及主要功能变化见[版本更新记录](docs/版本更新记录.md)。

盲评 + 多裁判 + 元评测的 LLM 评测框架。支持批量批跑待评测 agent 与竞品（如豆包），对**混合评测集**（有/无参考答案）做盲评，并用参考答案在最后**校验评测 agent 本身**的可靠性。

Web 评估台在通用问答链路之外还提供任务类录屏和垂域视觉评测。并非每个模式都启用全部机制：任务类当前固定使用终端用户单裁判，不运行多裁判聚合或元评测。

## 三条核心设计原则

1. **盲评**：被测模型只拿 `question+context`（绝不传参考答案）；裁判也不接收参考答案，靠 rubric + 多裁判 + 联网检索独立判断。
2. **参考答案做元评测**：参考答案最后才出场，作为 ground truth 校验"评测 agent 本身准不准"（不是测被测模型）。
3. **无参考答案题：模拟人工评测 + 补足人工缺点**——像一群不同背景的真人评测员那样评开放题，并用机制克服人工评测的固有问题（主观不一致、疲劳、知识盲区、位置/锚定偏差、规模小、不可复现）。

## 数据流

```
评测集 → [批跑] 被测模型盲答 → [盲评] 多裁判独立评判(可联网)
       → [元评测] 用参考答案校验评测 agent → [分析] 对比/胜率/弱点 → [报告] A对比 + B可靠性
```

---

## 安装

```powershell
# 1. 安装完整开发依赖（Python 3.10+；包含 Web 和 Pip 内置 FFmpeg）
python -m pip install -r requirements.txt

# 2. 配置密钥
cp .env.example .env                 # 填入 PROXY_API_KEY / TAVILY_API_KEY 等

# 3. 编辑配置（按你的模型/裁判）
#    config/models.yaml    被测模型（my_agent + 竞品）
#    config/judges.yaml    裁判（model / persona / 启用哪些工具）
#    config/rubrics.yaml   评测维度与权重
#    data/dataset.jsonl    你的评测集（示例 schema 见 data/）
```

只补充视频依赖可执行 `python -m pip install -e ".[video]"`。安装后运行
`python scripts/check_ffmpeg.py` 验证视频时长探测和真实抽帧，详见
[FFmpeg 安装与抽帧验证](docs/FFmpeg安装与抽帧验证.md)。

> ⚠️ **环境注意**：本机若 `python`（hermes venv）与 `pip`（anaconda）不一致，下面所有启动命令请用 `& "D:\ProgramData\anaconda3\python.exe" -m ...`，否则报 `ModuleNotFoundError`。

---

## 启动与终止

> 本项目**前后端一体**：FastAPI 后端同时托管前端页面（[web/static](src/auto_eval/web/static/)，Vue 3 CDN、**无需构建**）。**启动 Web 服务 = 前后端都起来了**，浏览器访问即可，没有独立的前端启动步骤。

### 方式 A：Web 评估台（推荐，有界面）

**启动**——在独立 PowerShell 终端运行，**保持窗口开着**：

```powershell
cd auto_eval_agent
$env:PYTHONPATH="D:\workspace\quick_test\auto_eval_agent\src"
python -m uvicorn auto_eval.web.server:app --host 0.0.0.0 --port 8502
```

看到 `Uvicorn running on http://0.0.0.0:8502` 后，浏览器打开 **http://localhost:8502** 。也可用 `--port <端口>` 覆盖端口，例如 `python -m uvicorn auto_eval.web.server:app --port 9000`。

界面支持垂域问答、回答对比、在线评估、过程盲评、任务类录屏、垂域视觉识别和垂域视觉综合评测等模式；粘贴文本或上传数据集后可预览，SSE 实时出结果，并支持历史、统计及多格式导出。任务类当前固定使用终端用户单裁判；其他问答模式仍可选择多个裁判。

评估配置中的“裁判模型服务”支持保存和切换 OpenAI 兼容 Provider、Base URL、
模型列表及 API Key。选择“跟随裁判角色默认配置”时继续使用
`config/judges.yaml`；选择某个 Provider 后，本批次所有裁判角色、分类和视觉
判断统一使用对应模型。Provider 配置保存在忽略目录 `runs/web_settings/`，API Key
加密存储且不会进入历史、导出或调用日志。服务器部署建议在 `.env` 固定设置
`AUTO_EVAL_CREDENTIAL_KEY`，避免迁移时丢失自动生成的本机加密密钥。
每个 Provider 可配置请求次数和时间窗口，评估或重跑时也可覆盖；默认每 1 秒最多 9 次，
同一服务进程内按 Provider/API 作用域平滑共享限速。

垂域问答的“评估配置 → 管理搜索服务”支持多组 Tavily、内部检索（`search_internal`）及内部 Google 代理（`google`）。
点“测试连通性”可用当前配置试搜一次，不保存配置。
垂域问答与事实性校验默认并行请求所有已启用的服务（包括同类型的不同账号）。请停用不希望参与检索的备用账号。
每个源先过滤空正文，再按各自的 TopK（1–20，旧配置及新增默认 3）取结果。内部检索和 Google 的召回量由请求体控制，
Tavily 请求的 max_results 等于 TopK；有效结果不足时不追加请求。结果按列表顺序交错合并、按 URL 去重，
最多返回各源 TopK 之和。“上移／下移”调整交错顺序。单源超时或报错不丢弃其他源的结果。
每个已保存的搜索服务可设置最大并发数（1–64，默认 8）。同一服务进程内，该服务的批量评估请求和连通性测试共用并发上限。
满额时在当前接口的超时预算内等待空位；等待超时按请求失败处理。修改上限无需重启，也不会取消正在请求的检索。
也可以为本批次指定一组或关闭检索（关闭的是 `web_search`，不影响 `fetch_page` 等独立工具）。
网页配置保存后对新批次和重跑立即生效，进行中的批次沿用启动时的配置。没有保存过配置时沿用
`config/judges.yaml` 和 `.env`；已保存的配置全部停用时，不回退到 YAML 检索。

内部检索和内部 Google 代理可直接在 Web 填写完整 HTTP(S) 接口 URL（含 POST 路径）、API Key 和签名标识
（`traffic_identity` 或 `cpId`），不需要预先配置环境变量。配置和试搜沿用评估台的访问权限；检索由服务端发出，不跟随重定向。
“请求体 JSON”是模板，例如 `{"from":"team","sregion":"cn","need_box_ids":[],"filters":{"language":"zh"}}`。
按目标接口填写任意业务字段，包括嵌套参数；实际请求保留这些字段，覆盖 `query`（内部检索还会生成 `sn`），再按工具协议签名。
不要把 Key 等敏感信息填入模板。Tavily 使用固定接口和请求格式，只需提供 Key。

`AUTO_EVAL_SEARCH_CONFIG` 保留给旧 Web 地址绑定和 YAML/CLI，用法见
[`config/search_providers.example.json`](config/search_providers.example.json)。使用 YAML/CLI 的内部检索或 Google 代理时，
仍需对应 `legacy` 条目和环境变量 Key；旧名 `search_plan_internal` 和 `SEARCH_PLAN_INTERNAL_API_KEY` 继续兼容。

搜索 Key 加密保存在 `runs/web_settings/search_providers.json`，不会返回给浏览器或写入任务历史。
搜索和模型服务都属于全局管理配置，应仅向可信操作者开放评估台。

**事实性校验**是与任务类、垂域问答并列的独立工作区。每行可粘贴 `query ||| answer`，也可上传含
`query`、`answer` 和可选 `context` 的 JSONL。API 使用 `POST /api/eval`，传入 `mode: "fact_check"` 与 `items`，
随后通过 `/api/eval/{task_id}/stream` 接收逐题结果。`question`、`回复内容` 和交互时间／地点字段沿用垂域问答的输入别名。
它复用现有模型与检索工具，使用轻量单裁判，不做垂域分类或打分。结果包含 `relevance`（`relevant` / `partial` / `irrelevant`）、
`truthfulness`（`ok` 核验通过 / `nok` 有事实错误 / `unclear` 无法确认 / `na` 不适用）、两维理由、`rationale`、待核验事实与证据。
只有所有事实都得到支持才判 `ok`；任何事实被有效证据反驳则判 `nok`；缺证或未核完不当成错误。三种适用结果的占比使用同一分母，不含 `na` 或技术失败。
裁判明细少于其识别的事实条数时，不会判为 `ok`。解析时拒绝同名键，只忽略已知的空 `facts2`。
最终 JSON 解析或校验失败时复用已有证据重试，不重新查证；含首次共最多三次，仍失败则记为技术失败，不当成 `unclear`。
该模式共用检索服务与并发上限，支持历史、重跑及 JSON／JSONL／CSV／XLSX 导出。
逐题结果下的「检索记录」默认折叠，可查看 `web_search` 的调用次数、关键词及返回的链接和摘要。

**终止**：在该终端按 `Ctrl+C`。

> 端口被占（进程没清干净）时强制清理 8502：
> ```powershell
> Get-NetTCPConnection -LocalPort 8502 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
> ```

### 方式 B：CLI（无界面，命令行一条龙）

```powershell
# 小批量先跑通
& "D:\ProgramData\anaconda3\python.exe" -m auto_eval.cli run -d data/dataset.jsonl --limit 20
# 全量
& "D:\ProgramData\anaconda3\python.exe" -m auto_eval.cli run -d data/dataset.jsonl
```

其他子命令：`eval-only`（复用已有答案只评测）、`list`（列历史运行）。CLI 跑完自动结束，无需单独终止。

产物在 `runs/<run_id>/`：`answers/`（盲答）、`verdicts/`（盲评）、`meta/`（元评测）、`reports/`（A 对比报告 + B 可靠性报告，各含 md/json）。

### 裁判明细日志（可选）

裁判调用明细默认开启，写入 `runs/judge_calls/YYYY-MM-DD/{task_id}/judge_calls.jsonl`，保存每轮 LLM 响应、工具完整返回和对话历史。可在 `.env` 设 `AUTO_EVAL_JUDGE_TRACE_ENABLED=false` 关闭，或通过 `AUTO_EVAL_JUDGE_TRACE_DIR` 覆盖默认根目录。旧默认值 `AUTO_EVAL_JUDGE_TRACE=runs/judge_calls.jsonl` 会自动使用新结构，其他自定义文件路径仍兼容精确写入。详见 [项目文档 §9 Q7](docs/项目文档.md)。

新调用在 `llm_rounds[].reasoning_content` 单独保存服务端返回的原生思考文本，
`thinking` 记录请求模式与实际思考证据，`thinking_summary` 汇总思考 Token 和原文记录情况。
正文中的 `<analysis>` 仍属于 `content`，不作为原生思考已开启的证据。
旧日志下载时可根据已有 `reasoning_tokens` 确认思考，但缺失的原文无法补回；
无思考原文且无正数 Token 时标记为未确认，不等于关闭。字段说明见[任务类评测文档](docs/操作类评测.md#裁判原生思考日志)。

---

## 目录

核心模块（完整说明见 [docs/项目文档.md](docs/项目文档.md)）：

- `schema.py` 数据模型｜`dataset.py` 数据加载 + reference 隔离
- `runners/` 可插拔模型适配（openai_compat / http / func / cli）
- `batch/` 异步批跑 + 限流 + 重试 + 断点续跑
- `judges/` 盲评引擎（rubric / pairwise / 多裁判集成 / 联网工具 / agent loop）
- `meta/` 元评测（客观真值 + 裁判校准）
- `analysis/` 聚合 / 对比 / case 挖掘 / 优化建议
- `report/` A 对比报告 + B 可靠性报告
- `cli.py` 命令行入口｜`web/` 前端评估台（FastAPI + Vue 3 CDN）

## 需要你补充的输入

1. 评测集样本（确认 `EvalItem` 字段对齐）；
2. 模型接入 key（代理 / 火山 ARK / Moonshot 等，按 `models.yaml` + `judges.yaml` 的 `api_key_env`）；
3. 自研 agent 的调用方式（HTTP / Python 函数 / 命令行 → 选对应 runner）；
4. 联网检索服务（可配置多个来源并行检索）；
5. 裁判模型须支持 function calling（glm-5.2 / glm-4.7 / Moonshot kimi 等可用；注意某些代理上的 deepseek-v4 会因 tools 格式报错，详见 [项目文档 §9 Q2](docs/项目文档.md)）。
