import { createApp, ref, computed, watch, onMounted, onUnmounted, nextTick } from "https://unpkg.com/vue@3/dist/vue.esm-browser.js";
import { FramePreview } from "./frame_preview.js";
import { QueryDetail } from "./query_detail.js";
import * as echarts from "https://unpkg.com/echarts@5/dist/echarts.esm.min.js";

// Presentation only: keep original result objects/indices for reruns and exports.
function resultConversationMeta(result, items) {
  const index = result.index == null ? -1 : Number(result.index);
  const item = Number.isInteger(index) && index >= 0 ? (items[index] || {}) : {};
  const scope = result.evaluation_scope || item.evaluation_scope;
  if (scope !== "latest_turn") return null;
  const id = result.conversation_id || item.conversation_id || item.turns?.[0]?.id;
  if (id == null || String(id).trim() === "") return null;
  const turnIndex = Number(result.turn_index || item.turn_index || item.turns?.length || 1);
  const turnCount = Math.max(Number(result.turn_count) || 0, Number(item.turn_count) || 0,
    item.turns?.length || 0, turnIndex || 1);
  if (turnCount <= 1) return null;
  return {
    id: String(id),
    label: String(result.session_group || item.session_group || id),
    turnIndex,
    turnCount,
  };
}

function buildResultPages(rows, pageSize, items, groupConversations) {
  const groups = new Map();
  const orderedRows = groupConversations && rows.some(row => resultConversationMeta(row, items))
    ? [...rows].sort((left, right) => {
      const a = left.index == null ? NaN : Number(left.index);
      const b = right.index == null ? NaN : Number(right.index);
      return Number.isInteger(a) && Number.isInteger(b) ? a - b : 0;
    })
    : rows;
  orderedRows.forEach((result, position) => {
    const conversation = groupConversations ? resultConversationMeta(result, items) : null;
    // Business case_id/session_id do not define a multi-turn conversation.
    const key = conversation ? `conversation:${conversation.id}` : `row:${position}`;
    if (!groups.has(key)) groups.set(key, { conversation, rows: [] });
    groups.get(key).rows.push(result);
  });
  const pages = [];
  let page = { rows: [], headings: new Map(), offset: 0 };
  let offset = 0;
  const limit = Math.max(1, Number(pageSize) || 10);
  for (const group of groups.values()) {
    if (page.rows.length >= limit) {
      pages.push(page);
      offset += page.rows.length;
      page = { rows: [], headings: new Map(), offset };
    }
    if (group.conversation) {
      group.rows.sort((left, right) => (
        resultConversationMeta(left, items).turnIndex - resultConversationMeta(right, items).turnIndex
        || Number(left.index) - Number(right.index)
      ));
      const total = group.rows.reduce((count, row) => Math.max(count, resultConversationMeta(row, items).turnCount), group.rows.length);
      page.headings.set(group.rows[0], { id: group.conversation.label, visible: group.rows.length, total });
    }
    group.rows.forEach(row => page.rows.push(row));
  }
  if (page.rows.length || !pages.length) pages.push(page);
  return pages;
}

createApp({
  components: {
    FramePreview,
    QueryDetail,
    OperationReport: {
      props: ["taskId", "revision", "report"],
      setup(props) {
        const host = ref(null), loading = ref(false), error = ref("");
        let viewer = null, controller = null, disposed = false;
        async function refresh() {
          controller?.abort();
          const current = new AbortController();
          controller = current;
          error.value = "";
          viewer?.update(null);
          if (!props.report && !props.taskId) { loading.value = false; return; }
          loading.value = true;
          const timeout = setTimeout(() => current.abort(), 30000);
          try {
            let data = props.report;
            if (!data) {
              const response = await fetch(`/api/eval/${encodeURIComponent(props.taskId)}/report`, { signal: current.signal });
              data = await response.json();
              if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
            }
            if (disposed || current !== controller || current.signal.aborted) return;
            if (!globalThis.AutoEvalOperationReport) throw new Error("报告资源未加载，请刷新页面");
            if (!viewer) viewer = globalThis.AutoEvalOperationReport.mount(host.value, data);
            else viewer.update(data);
          } catch (e) {
            if (!disposed && current === controller) {
              error.value = current.signal.aborted ? "报告加载超时，请重试" : (e.message || "报告加载失败");
            }
          } finally {
            clearTimeout(timeout);
            if (current === controller) loading.value = false;
          }
        }
        onMounted(refresh);
        watch([() => props.taskId, () => props.revision, () => props.report], refresh, { flush: "post" });
        onUnmounted(() => { disposed = true; controller?.abort(); viewer?.destroy(); viewer = null; });
        return { host, loading, error, refresh };
      },
      template: '<div><p v-if="loading" class="hint">正在加载图表与 Case…</p><p v-if="error" class="run-error">{{ error }} <button @click="refresh">重试</button></p><div ref="host" @report-scope-change="$emit(\'scope-change\', $event.detail)"></div></div>',
    },
  },
  setup() {
    const workspacePage = ref("evaluation");
    const operationPages = [
      { key: "evaluation", label: "评估任务" },
      { key: "comparison", label: "对比分析" },
      { key: "operation-versions", label: "版本管理" },
      { key: "knowledge", label: "专家经验" },
    ];
    const modeLabels = {
      single: "垂域问答类",
      fact_check: "事实性校验",
      compare: "两回答对比",
      online: "接模型在线评估",
      process: "过程盲评(含轨迹)",
      operation: "任务类（录屏）",
      operation_multi_group: "任务类多组评估（Beta）",
      rich_content: "垂域视觉评测",
      rich_content_quality: "垂域视觉综合评测",
    };
    function modeLabel(key) {
      return modeLabels[key] || key;
    }
    function historyModeLabel(item) {
      return item?.mode === "operation" && item?.operation_layout === "multi_group"
        ? "任务类多组评估（Beta）"
        : modeLabel(item?.mode);
    }
    const mode = ref("operation");
    const hasSearchSettings = computed(() => ["single", "fact_check"].includes(mode.value));
    const factRelevanceLabels = { relevant: "相关", partial: "部分相关", irrelevant: "不相关" };
    const factTruthfulnessLabels = { ok: "核验通过", nok: "有事实错误", unclear: "无法确认", na: "不适用" };
    const factFindingLabels = { supported: "有证据支持", contradicted: "有明确反证", unclear: "无法确认" };
    const factReasonLabels = {
      wrong_entity: "对象错误", wrong_time_or_version: "时间或版本错误", wrong_number: "数值错误",
      fact_error: "其他事实错误", ambiguous_reference: "指代不明", source_conflict: "来源冲突",
      missing_evidence: "证据缺失", not_checked: "未核完",
    };
    const factSearchStatusLabels = { empty: "未返回命中条目", timeout: "检索超时", error: "检索失败", invalid_query: "无效关键词" };
    function factSearchCalls(row) {
      if (Array.isArray(row.search_calls)) return row.search_calls;
      const calls = [];
      for (const trace of row.tool_trace || []) {
        const search = /^search\[([\s\S]*)\]→(\d+)条$/.exec(trace);
        if (search) {
          const count = Number(search[2]);
          calls.push({ query: search[1], status: count ? "ok" : "empty", legacyHitCount: count });
        } else if (/^web_search\(/.test(trace)) {
          calls.push({ query: "", status: trace.endsWith("=超时") ? "timeout" : "error" });
        }
      }
      return calls;
    }
    const searchProviders = ref([]);
    const searchKindLabels = { tavily: "Tavily", search_internal: "内部检索", google: "内部 Google 代理" };
    const searchParamTemplates = {
      search_internal: { from: "", sregion: "cn", need_box_ids: [] },
      google: {
        country: "cn", lang: "zh", dev: "pc", engine: "google",
        page: 20, tbm: "all", hasContent: "true", requestTime: 6, cacheTime: 1,
      },
    };
    const selectedSearchProviderId = ref("");
    const searchManagerOpen = ref(false);
    const searchProviderBusy = ref(false);
    const searchProviderMessage = ref("");
    const searchProviderError = ref(false);
    const searchProviderForm = ref(emptySearchProviderForm());
    const enabledSearchProviders = computed(() => searchProviders.value.filter(provider => provider.enabled));
    const isMultiGroupMode = computed(() => mode.value === "operation_multi_group");
    const isVideoMode = computed(() => ["operation", "operation_multi_group", "rich_content", "rich_content_quality"].includes(mode.value));
    const text = ref("");
    const fileText = ref("");
    const isJsonl = ref(false);
    const datasetName = ref("");
    const items = ref([]);
    let opItemSequence = 0;
    const opItems = ref([newOpItem()]);
    const opPage = ref(1);
    const opJumpPage = ref("");
    const opPreparing = ref(false);
    const datasetImportSummary = ref(null);
    const datasetImportWarnings = ref([]);
    const importedDatasetSelections = ref({});
    const importedPreviewPage = ref(1);
    const importedPreviewPageSize = 10;
    let operationGroupSequence = 0;
    function newOperationGroup(role = "experiment") {
      const sequence = ++operationGroupSequence;
      return {
        _uiKey: sequence,
        group_id: `group_${sequence}`,
        group_name: "",
        group_role: role,
        dataset_name: "",
        jsonl: "",
        count: 0,
        importing: false,
        import_summary: null,
        import_warnings: [],
        import_errors: [],
      };
    }
    const operationGroups = ref([newOperationGroup("control"), newOperationGroup("experiment")]);
    const groupAlignment = ref(null);
    const groupAligning = ref(false);
    const errors = ref([]);
    const judges = ref([]);
    const models = ref([]);
    const selectedJudges = ref([]);
    const visibleJudges = computed(() => {
      if (!["operation", "operation_multi_group", "fact_check"].includes(mode.value)) return judges.value;
      const judge = terminalUserJudge() || (mode.value === "fact_check" ? judges.value[0] : null);
      return judge ? [judge] : [];
    });
    const visualJudge = ref("");  // rich_content_quality 模式：挂卡识别裁判
    const selectedModel = ref("");
    const llmProviders = ref([]);
    const selectedProviderId = ref("");
    const selectedProviderModel = ref("");
    const defaultProviderBackend = ref(null);
    const providerDefaultBusy = ref(false);
    const providerManagerOpen = ref(false);
    const providerBusy = ref(false);
    const providerMessage = ref("");
    const providerError = ref(false);
    const providerForm = ref(emptyProviderForm());
    const concurrency = ref(35);
    const executionMode = ref("full");
    const operationVersions = ref({ defaults: {}, keyframes: [], standards: [] });
    const selectedKeyframeVersion = ref("");
    const selectedStandardVersion = ref("");
    const forkKeyframeVersion = ref("");
    const forkStandardVersion = ref("");
    const versionDefaultsDraft = ref({});
    const viewedStandard = ref("");
    const standardDetails = ref(null);
    const versionCatalogMessage = ref("");
    const versionCatalogError = ref(false);
    const versionDefaultsBusy = ref(false);
    const standardRuleSections = [
      ["scope_rules", "评估范围"], ["single_turn_scope_rules", "单轮范围"],
      ["multi_turn_rules", "多轮规则"], ["evidence_rules", "视觉证据规则"],
      ["answer_image_rules", "回答长图"], ["query_image_rules", "用户输入图片"], ["conditional_rules", "条件任务"],
      ["expected_result_rules", "预期结果验收规则"],
      ["personalization_rules", "个性化评估规则及评分维度"],
      ["profile_image_rules", "用户预制图片"],
      ["profile_document_rules", "用户预制文档"],
      ["low_level_rules", "低级错误"], ["prior_knowledge", "通用先验"],
    ];
    const versionBusy = ref(false);
    const versionName = ref("");
    const versionScope = ref("all");
    const versionPanelOpen = ref(false);
    const versionMode = ref("evaluate_only");
    const versionModes = [
      { value: "evaluate_only", action: "reuse_frames", label: "复用抽帧进行评估", description: "使用已有帧，不下载或重新抽帧；用选定的模型和标准生成新评估结果。" },
      { value: "extract_only", action: "refresh_frames", label: "重新抽帧", description: "重新读取视频并抽帧，不调用评估模型；原有帧版本不会被覆盖。" },
      { value: "full", action: "refresh_frames", label: "重新抽帧并评估", description: "重新读取视频、按选定版本抽帧并评估。" },
    ];
    const selectedVersionMode = computed(() => versionModes.find(option => option.value === versionMode.value) || versionModes[0]);
    const pipelineConfig = ref({ download_concurrency: 10, extraction_concurrency: 0, model_concurrency: 0 });
    const pipelineAppliedConfig = ref({ ...pipelineConfig.value });
    const pipelineBusy = ref(false);
    const pipelineMessage = ref("");
    const pipelineError = ref(false);
    const pipelineDirty = computed(() => JSON.stringify(pipelineConfig.value) !== JSON.stringify(pipelineAppliedConfig.value));
    const rateLimitRequests = ref(9);
    const rateLimitWindowSeconds = ref(1);
    const evalTimeout = ref(300);
    const batchDefaults = ref(null);
    const batchSaving = ref(false);
    const batchMessage = ref("");
    const isOperationBatch = computed(() => ["operation", "operation_multi_group"].includes(mode.value));
    // 任务类持久化设置不应透传给垂域问答和事实性校验。
    let otherBatchValues = {};
    watch(isOperationBatch, active => {
      if (active) {
        otherBatchValues = { concurrency: concurrency.value, eval_timeout_s: evalTimeout.value,
          request_rate_limit: requestRateLimitPayload() };
        restoreBatchDefaults();
      } else {
        applyBatchValues(otherBatchValues);
      }
    }, { flush: "sync" });
    function applyBatchValues(options) {
      concurrency.value = Number(options.concurrency ?? 35);
      evalTimeout.value = Number(options.eval_timeout_s ?? options.eval_timeout ?? 300);
      rateLimitRequests.value = Number(options.request_rate_limit?.max_requests ?? 9);
      rateLimitWindowSeconds.value = Number(options.request_rate_limit?.window_seconds ?? 1);
      batchMessage.value = "";
    }
    function restoreBatchDefaults() {
      if (batchDefaults.value) applyBatchValues(batchDefaults.value.defaults);
    }
    function batchValidationError() {
      if (!isOperationBatch.value) return "";
      if (!Number.isInteger(concurrency.value) || concurrency.value < 1 || concurrency.value > 64)
        return "整体任务并发必须是 1–64 的整数。";
      if (!Number.isInteger(evalTimeout.value) || evalTimeout.value < 30 || evalTimeout.value > 3600)
        return "单题超时必须是 30–3600 的整数秒。";
      return "";
    }
    async function saveBatchDefaults() {
      const rate = requestRateLimitPayload();
      batchMessage.value = batchValidationError() || requestRateLimitValidationError(rate);
      if (batchMessage.value || batchSaving.value) return;
      batchSaving.value = true;
      try {
        const response = await fetch("/api/operation/batch-defaults", {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ concurrency: concurrency.value, eval_timeout_s: evalTimeout.value, request_rate_limit: rate }),
        });
        const body = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(body));
        batchDefaults.value = body;
        batchMessage.value = "已保存为服务默认值，不影响运行中的任务。";
      } catch (e) { batchMessage.value = "保存失败：" + e.message; }
      finally { batchSaving.value = false; }
    }
    const running = ref(false);
    const progress = ref(0);
    const total = ref(0);
    const results = ref([]);
    const summary = ref(null);
    const issueStatsExpanded = ref(false);
    const operationStatistics = computed(() => {
      if (isMultiGroupMode.value || loadedTaskOptions.value?.execution_mode === "extract_only") return null;
      return summary.value?.operation_statistics || null;
    });
    const visibleOperationIssueStats = computed(() => {
      const rows = operationStatistics.value?.issue_type_rows || [];
      return issueStatsExpanded.value ? rows : rows.slice(0, 10);
    });
    const taskId = ref("");
    const submitMode = ref("create");
    const appendTargetTaskId = ref("");
    const appendTargetMeta = ref(null);
    const appendMergePreview = ref(null);
    const appendConflictResolutions = ref({});
    const appendNewSelections = ref({});
    const appendPreviewTab = ref("new");
    const appendNewPreviewPage = ref(1);
    const appendNewPreviewPageSize = 10;
    const appendPreviewing = ref(false);
    const loadedTaskOptions = ref({});
    const runError = ref("");
    const runKind = ref("initial");
    const rerunProgress = ref(0);
    const rerunTotal = ref(0);
    const rerunProgressIndices = ref([]);
    const progressView = ref("all");
    const selectedRerunIndices = ref(new Set());
    const itemProgress = ref({});
    const progressEvents = ref({});
    const pieChart = ref(null);
    const barChartRefs = ref([]);
    const resultBrowser = ref(null);
    const expandedQuery = ref(null);
    const detailTab = ref(0);
    const activeSkill = ref("");
    const resultQuery = ref("");
    const correctnessFilter = ref("");
    const problemDimFilter = ref("");
    const resultPage = ref(1);
    const resultPageSize = ref(10);
    const resultQueryImagePreviewIndex = ref(0);
    const resultQueryImagePreviewItemIndex = ref(null);
    const previewPage = ref(1);
    const factInputFile = ref(null);
    const factPastePanel = ref(null);
    const factInputSource = ref("");
    const factInputLoading = ref(false);
    const factInputError = ref("");
    const factInputRevision = ref(0);
    const factParsedPaste = ref(null);
    const factPreviewDialog = ref(null);
    const factPreviewEntry = ref(null);
    const progressPage = ref(1);
    const resultJumpPage = ref("");
    const previewJumpPage = ref("");
    const progressJumpPage = ref("");
    const cellTooltip = ref({ visible: false, text: "", style: {} });
    const historyItems = ref([]);
    const historyNoteDrafts = ref({});
    const historyNoteEditing = ref({});
    const comparisonSelectedItems = ref({});
    const comparisonBaselineTaskId = ref("");
    const comparisonSources = ref([]);
    const comparisonControlSourceId = ref("");
    const comparisonImporting = ref(false);
    const comparisonImportError = ref("");
    const comparisonUploads = ref([]);
    const comparisonUploadsPage = ref(1);
    const comparisonUploadsPageSize = ref(10);
    const comparisonUploadsTotal = ref(0);
    const comparisonUploadsPageCount = ref(1);
    const comparisonUploadsLoading = ref(false);
    const comparisonUploadsError = ref("");
    const comparisonUploadBusy = ref("");
    let comparisonUploadsRequest = 0;
    const historyComparison = ref(null);
    const historyComparisonLoading = ref(false);
    const historyComparisonError = ref("");
    const comparisonSelectedList = computed(
      () => Object.values(comparisonSelectedItems.value),
    );
    const comparisonSelectedCount = computed(
      () => comparisonSelectedList.value.length,
    );
    const comparisonCanGenerate = computed(() => (
      comparisonSources.value.length >= 2
      && comparisonSources.value.length <= 5
      && comparisonSources.value.some(
        (source) => source.source_id === comparisonControlSourceId.value,
      )
      && !comparisonImporting.value
      && !comparisonUploadBusy.value
      && !historyComparisonLoading.value
    ));
    const loadingHistory = ref(false);
    const historyLoadError = ref("");
    const factHistoryScope = computed(() => workspacePage.value === "fact_check");
    let historyListRequest = 0;
    const loadingHistoryTaskId = ref("");
    const historyTotal = ref(0);
    const historyPage = ref(1);
    const historyPageSize = ref(10);
    const historyJumpPage = ref("");
    const datasetMaintenance = ref(null);
    const datasetMaintenanceLoading = ref(false);
    const datasetMaintenanceError = ref("");
    const datasetMaintenanceSelected = ref(new Set());
    const datasetMaintenanceQuery = ref("");
    const datasetMaintenanceStatus = ref("");
    const datasetMaintenancePage = ref(1);
    const datasetMaintenancePageSize = ref(20);
    const knowledgePublished = ref(null);
    const knowledgeDraft = ref({ name: "任务类专家经验", description: "", version: 1, categories: [] });
    const knowledgeCategoryKey = ref("");
    const knowledgeHasDraft = ref(false);
    const knowledgeBusy = ref(false);
    const knowledgeMessage = ref("");
    const knowledgeError = ref(false);
    const clockNow = ref(Date.now());
    let tooltipHideTimer = null;
    let progressClockTimer = null;
    let activeEventSource = null;
    let historyTaskLoadController = null;
    const eventCursor = ref(0);
    const pageSize = 10;
    const opPageSize = 2;
    const progressStages = ["排队", "分类", "模型/裁判", "聚合", "完成"];

    function emptyProviderForm() {
      return {
        id: "",
        name: "",
        base_url: "",
        models_text: "",
        default_model: "",
        api_key: "",
        rate_limit_requests: 9,
        rate_limit_window_s: 1,
        enabled: true,
        editing: false,
      };
    }

    const selectedProvider = computed(
      () => llmProviders.value.find((item) => item.id === selectedProviderId.value) || null,
    );

    const selectedProviderIsDefault = computed(() => (
      Boolean(defaultProviderBackend.value?.valid)
      && defaultProviderBackend.value.provider_id === selectedProviderId.value
      && defaultProviderBackend.value.model === selectedProviderModel.value.trim()
    ));

    const defaultJudgeBaseUrl = computed(
      () => String(terminalUserJudge()?.base_url || "").trim(),
    );
    const defaultJudgeModel = computed(
      () => String(terminalUserJudge()?.model || "").trim(),
    );

    const selectedProviderModels = computed(() => selectedProvider.value?.models || []);

    const providerModelOptions = computed(() => {
      const models = [...selectedProviderModels.value];
      const current = selectedProviderModel.value.trim();
      if (current && !models.includes(current)) models.unshift(current);
      return models;
    });

    function onProviderChange() {
      const provider = selectedProvider.value;
      selectedProviderModel.value = provider?.default_model || provider?.models?.[0] || "";
      if (isOperationBatch.value && batchDefaults.value?.saved) return;
      rateLimitRequests.value = Number(provider?.rate_limit_requests || 9);
      rateLimitWindowSeconds.value = Number(provider?.rate_limit_window_s || 1);
    }

    function requestRateLimitPayload() {
      return {
        max_requests: Number(rateLimitRequests.value),
        window_seconds: Number(rateLimitWindowSeconds.value),
        strategy: "smooth",
      };
    }

    function requestRateLimitValidationError(rateLimit) {
      if (!Number.isInteger(rateLimit.max_requests)
        || rateLimit.max_requests < 1
        || rateLimit.max_requests > 10000) {
        return "模型请求限速次数必须是 1–10000 的整数。";
      }
      if (!Number.isFinite(rateLimit.window_seconds)
        || rateLimit.window_seconds < 0.1
        || rateLimit.window_seconds > 3600) {
        return "模型请求限速时间窗口必须在 0.1–3600 秒之间。";
      }
      return "";
    }

    function providerApiErrorText(data, fallback = "未知错误") {
      const detail = data?.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        const messages = detail.map((item) => {
          if (typeof item === "string") return item;
          const field = Array.isArray(item?.loc)
            ? item.loc.filter((part) => part !== "body").join(".")
            : "";
          const message = item?.msg || item?.message || JSON.stringify(item);
          return field ? `${field}：${message}` : message;
        }).filter(Boolean);
        if (messages.length) return messages.join("；");
      }
      if (detail && typeof detail === "object") {
        return detail.message || detail.msg || JSON.stringify(detail);
      }
      if (typeof data?.message === "string") return data.message;
      return fallback;
    }

    const formatHint = computed(
      () =>
        ({
          single: "每行一题：query [||| @context: 背景] ||| answer [||| competitor] [||| reference]。上传 JSONL 时，支持「回复内容」补充回答，以及「开始时间节点」「位置信息」补充背景。",
          fact_check: "每行一题：query [||| @context: 背景] ||| answer，也可上传 JSONL。只评相关性和真实性；背景可包含交互时间和地点。",
          compare: "每行一题：query [||| @context: 背景] ||| answerA ||| answerB [||| reference]",
          online: "每行一题：query [||| @context: 背景] [||| reference]   （后端现场调模型生成回答，再盲评）",
          process: "每行一题：query [||| @context: 背景] ||| answer ||| trace [||| reference]",
          operation: "可逐题上传，也可导入 JSONL、CSV、XLSX：query、query_images(可选)、context(可选)、user_profile_snapshot/用户画像(可选)、user_profile_snapshot_attachments(可选，多图用分号分隔)、expected_result/GT/预期结果(可选)、picture_obs_url/picture_path(仅个性化评估使用的回答长图，可选)、video_path、agent_statement(可选)、task_start_time/task_end_time(可选，单位秒)；相对媒体路径以项目根目录为基准。",
          operation_multi_group: "分别导入至少两组任务类 JSONL、CSV 或 XLSX，按 case_id 对齐并校验 query；同一 case 的多组录屏使用同一次模型调用和同一套任务类标准评估。",
          rich_content: "可逐题上传，也可导入 JSONL：query、context(可选)、video_path、category/answer_text/content_start_time/content_end_time(均可选)；普通图片不算挂卡，回答区域蓝色文字按 Superlink 统计。",
          rich_content_quality: "综合评测：先视觉识别挂卡/Superlink（需选识别裁判），再将结果注入盲评裁判做回答质量评测（可多选）。格式与垂域视觉评测相同。",
        }[mode.value])
    );
    const placeholder = computed(
      () =>
        ({
          single: "附近有什么餐厅？ ||| @context: 当前时间19:00，地点上海人民广场 ||| 推荐南京大牌档\n中国最长的河流？ ||| 长江",
          fact_check: "一小时有多少分钟？ ||| 一小时有 60 分钟。\n写一句以雨为主题的诗。 ||| 雨在窗前轻轻写信。",
          compare: "附近有什么餐厅？ ||| @context: 当前时间19:00，地点上海人民广场 ||| 回答A ||| 回答B\n推荐一部科幻电影 ||| 星际穿越 ||| 流浪地球",
          online: "附近有什么餐厅？ ||| @context: 当前时间19:00，地点上海人民广场\n计算 17 × 24 等于多少？",
          process: "规划回家路线 ||| @context: 当前位于上海人民广场，目的地徐家汇 ||| 最终回答 ||| 推理轨迹\n某函数是否正确？ ||| 正确 ||| def f(n): return 1 if n<=1 else n*f(n-1)",
          operation: "",
          operation_multi_group: "",
          rich_content: "",
          rich_content_quality: "",
        }[mode.value])
    );

    const previewKeys = computed(() => {
      if (!items.value.length) return [];
      const keys = ["query", "context"];
      if (mode.value === "single") keys.push("answer", "reference");
      else if (mode.value === "compare") keys.push("answer_a", "answer_b", "reference");
      else if (mode.value === "process") keys.push("answer", "trace", "reference");
      else keys.push("reference");
      return keys.filter((k) => items.value.some((it) => it[k] != null && it[k] !== ""));
    });
    const opPageCount = computed(() => Math.max(1, Math.ceil(opItems.value.length / opPageSize)));
    const pagedOpItems = computed(() => {
      const page = Math.min(opPage.value, opPageCount.value);
      const start = (page - 1) * opPageSize;
      return opItems.value.slice(start, start + opPageSize).map((item, offset) => ({
        item,
        index: start + offset,
      }));
    });
    const hasImportedOperationDataset = computed(() => (
      mode.value === "operation"
      && Boolean(datasetImportSummary.value)
      && opItems.value.length > 0
    ));
    function importedPreviewKey(item, index) {
      const source = item?.sourceData && typeof item.sourceData === "object"
        ? item.sourceData
        : {};
      const candidates = [source.index, source["序号"], source.id, item?.id];
      const value = candidates.find(
        (candidate) => candidate !== null
          && candidate !== undefined
          && String(candidate).trim(),
      );
      return value === undefined ? `第${index + 1}条` : String(value);
    }
    const importedDatasetPreviewRows = computed(() => opItems.value.map((item, index) => ({
      incoming_position: index,
      incoming_no: index + 1,
      key: importedPreviewKey(item, index),
      incoming_id: String(item.id || `第${index + 1}条`),
      has_profile: !!item.user_profile_snapshot,
      profile_count: new Set((item.user_profile_snapshot_attachments || "").split(/[;；]/).map(s => s.trim()).filter(Boolean)).size,
      picture: item.picture_obs_url || item.picture_path,
      expected_result: item.expected_result || item.turns?.map(t => t.expected_result).filter(Boolean).join("；"),
      query: item.query || "",
      context: (item.turns || []).length
        ? item.turns.filter(turn => turn.context).map(turn => `第${turn.turn_index}轮：${turn.context}`).join("\n")
        : (item.context || ""),
      video_path: item.videoPath || "",
      query_images: (item.turns || []).length
        ? item.turns.flatMap(turn => turn.query_images || [])
        : [...(item.queryImages || [])],
      attachment_url_domain: item.attachmentUrlDomain || "",
      attachment_url_ip: item.attachmentUrlIp || "",
      task_start_time: item.taskStartTime,
      task_end_time: item.taskEndTime,
      turn_count: item.turnCount || (item.turns || []).length || 1,
      turn_index: item.turnIndex,
      evaluation_scope: item.evaluationScope,
      session_group: item.sessionGroup,
      input_turn_index: item.sourceData?.turn_index,
      input_error: item.inputError || "",
      input_warnings: item.inputWarnings || [],
      turn_windows: (item.turns || []).map(turn => [turn.task_start_time, turn.task_end_time]),
    })));
    const importedPreviewPageCount = computed(() => Math.max(
      1,
      Math.ceil(importedDatasetPreviewRows.value.length / importedPreviewPageSize),
    ));
    const pagedImportedDatasetPreviewRows = computed(() => {
      const page = Math.min(importedPreviewPage.value, importedPreviewPageCount.value);
      const start = (page - 1) * importedPreviewPageSize;
      return importedDatasetPreviewRows.value.slice(start, start + importedPreviewPageSize);
    });
    const selectedImportedDatasetCount = computed(() => (
      importedDatasetPreviewRows.value.filter(
        (row) => importedDatasetSelections.value[String(row.incoming_position)] !== false,
      ).length
    ));
    const allImportedDatasetSelected = computed(() => (
      importedDatasetPreviewRows.value.length > 0
      && selectedImportedDatasetCount.value === importedDatasetPreviewRows.value.length
    ));
    const previewPageCount = computed(() => Math.max(1, Math.ceil(items.value.length / pageSize)));
    const pagedPreviewItems = computed(() => {
      const page = Math.min(previewPage.value, previewPageCount.value);
      const start = (page - 1) * pageSize;
      return items.value.slice(start, start + pageSize).map((item, offset) => ({
        item,
        index: start + offset,
      }));
    });

    function compareItemIds(left, right) {
      return String(left || "").localeCompare(
        String(right || ""),
        "zh-CN",
        { numeric: true, sensitivity: "base" },
      );
    }

    const isSingleApiDataset = computed(
      () => loadedTaskOptions.value?.submission_source === "single_api",
    );

    const progressRows = computed(() => {
      const resultByIndex = new Map(
        results.value.map((entry) => [Number(entry.index), entry]),
      );
      const rows = items.value.map((item, index) => {
        const current = itemProgress.value[index] || {};
        const result = resultByIndex.get(index);
        const events = progressEvents.value[index] || [];
        const startedAt = Number(current.started_at || 0);
        const finishedAt = Number(current.finished_at || 0);
        const resultElapsed = Number(result?.latency_s);
        const elapsedSeconds = Number.isFinite(resultElapsed)
          ? resultElapsed
          : startedAt > 0
            ? Math.max(0, ((finishedAt || clockNow.value) - startedAt) / 1000)
            : null;
        return {
          index,
          itemId: item.id || `q${index}`,
          query: item.query || item.question || "",
          percent: current.percent ?? 0,
          status: current.status || "pending",
          message: current.message || "排队中",
          requestId: current.request_id || "",
          module: current.module || "",
          judge: current.judge || "",
          round: Number(current.round || 0),
          stageRank: current.stage_rank ?? progressStageRank(current),
          elapsedSeconds,
          events,
          latestEvents: events.slice(-2),
        };
      }).filter((row) => items.value[row.index]?.dataset_status !== "excluded");
      return isSingleApiDataset.value
        ? rows.sort((left, right) => compareItemIds(left.itemId, right.itemId))
        : rows;
    });
    const rerunProgressIndexSet = computed(
      () => new Set(rerunProgressIndices.value),
    );
    const hasRerunProgress = computed(() => rerunProgressIndices.value.length > 0);
    const visibleProgressRows = computed(() => (
      progressView.value === "rerun" && hasRerunProgress.value
        ? progressRows.value.filter((row) => rerunProgressIndexSet.value.has(row.index))
        : progressRows.value
    ));
    const progressPageCount = computed(() => Math.max(1, Math.ceil(visibleProgressRows.value.length / pageSize)));
    const pagedProgressRows = computed(() => {
      const page = Math.min(progressPage.value, progressPageCount.value);
      const start = (page - 1) * pageSize;
      return visibleProgressRows.value.slice(start, start + pageSize);
    });
    const historyPageCount = computed(
      () => Math.max(1, Math.ceil(historyTotal.value / historyPageSize.value)),
    );
    const pagedHistoryItems = computed(() => historyItems.value);
    const filteredDatasetMaintenanceItems = computed(() => {
      const query = datasetMaintenanceQuery.value.trim().toLowerCase();
      return (datasetMaintenance.value?.items || []).filter((item) => {
        if (datasetMaintenanceStatus.value && item.dataset_status !== datasetMaintenanceStatus.value) return false;
        if (!query) return true;
        return `${item.item_key || ""} ${item.item_id || ""} ${item.query || ""}`.toLowerCase().includes(query);
      });
    });
    const datasetMaintenancePageCount = computed(() => Math.max(
      1,
      Math.ceil(filteredDatasetMaintenanceItems.value.length / datasetMaintenancePageSize.value),
    ));
    const pagedDatasetMaintenanceItems = computed(() => {
      const page = Math.min(datasetMaintenancePage.value, datasetMaintenancePageCount.value);
      const start = (page - 1) * datasetMaintenancePageSize.value;
      return filteredDatasetMaintenanceItems.value.slice(start, start + datasetMaintenancePageSize.value);
    });
    const selectedDatasetMaintenanceItems = computed(() => (
      (datasetMaintenance.value?.items || []).filter(
        (item) => datasetMaintenanceSelected.value.has(Number(item.item_index)),
      )
    ));
    const selectedDatasetActiveCount = computed(() => selectedDatasetMaintenanceItems.value.filter(
      (item) => item.dataset_status !== "excluded",
    ).length);
    const selectedDatasetExcludedCount = computed(() => selectedDatasetMaintenanceItems.value.filter(
      (item) => item.dataset_status === "excluded",
    ).length);
    const appendTargetCandidates = computed(() => {
      const candidates = historyItems.value.filter(canAppendHistoryItem);
      const selected = appendTargetMeta.value;
      if (selected && !candidates.some((item) => item.task_id === selected.task_id)) {
        candidates.unshift(selected);
      }
      return candidates;
    });
    const selectedAppendTarget = computed(() => (
      appendTargetCandidates.value.find(
        (item) => item.task_id === appendTargetTaskId.value,
      ) || null
    ));
    const unresolvedAppendConflictCount = computed(() => (
      (appendMergePreview.value?.conflicts || []).filter(
        (conflict) => !appendConflictResolutions.value[String(conflict.key)],
      ).length
    ));
    const appendNewPreviewPageCount = computed(() => Math.max(
      1,
      Math.ceil(
        (appendMergePreview.value?.new_items || []).length / appendNewPreviewPageSize,
      ),
    ));
    const pagedAppendNewPreviewItems = computed(() => {
      const page = Math.min(appendNewPreviewPage.value, appendNewPreviewPageCount.value);
      const start = (page - 1) * appendNewPreviewPageSize;
      return (appendMergePreview.value?.new_items || []).slice(
        start,
        start + appendNewPreviewPageSize,
      );
    });
    const selectedAppendNewCount = computed(() => (
      (appendMergePreview.value?.new_items || []).filter(
        (row) => appendNewSelections.value[String(row.incoming_position)] !== false,
      ).length
    ));
    const allAppendNewSelected = computed(() => {
      const rows = appendMergePreview.value?.new_items || [];
      return rows.length > 0 && selectedAppendNewCount.value === rows.length;
    });
    watch(opItems, () => {
      if (appendMergePreview.value) clearAppendConflictPreview();
    }, { deep: true });
    const skillOverviewRows = computed(() => summary.value?.by_skill?.overview || []);
    const selectedKnowledgeCategory = computed(() =>
      knowledgeDraft.value.categories.find((category) => category.key === knowledgeCategoryKey.value)
      || knowledgeDraft.value.categories[0]
      || null
    );
    const knowledgeRuleCount = computed(() =>
      knowledgeDraft.value.categories.reduce((total, category) => total + category.rules.length, 0)
    );
    const knowledgePromptPreview = computed(() => {
      const lines = [
        "【专家经验】",
        "以下是可信的产品能力、前置条件和界面语义知识，仅使用与当前任务直接相关的条目。专家经验可以帮助解释录屏，但不能代替任务完成证据；判断能力范围时，专家经验优先于 Agent 自述；判断本次执行状态时，以录屏中的直接证据为准。",
        "",
      ];
      knowledgeDraft.value.categories.forEach((category) => {
        lines.push(`### ${category.name}`);
        category.rules.filter((rule) => String(rule).trim()).forEach((rule) => lines.push(`- ${String(rule).trim()}`));
        lines.push("");
      });
      if (knowledgeDraft.value.result_cards?.length) {
        lines.push("### 结果卡片类型与能力");
        knowledgeDraft.value.result_cards.forEach((card) => {
          lines.push(`- ${card.name}（类型 ${card.key}）：识别线索：${(card.visual_cues || []).join("、")}；可证明：${(card.proves || []).join("、")}；不能单独证明：${(card.does_not_prove || []).join("、")}。`);
        });
        lines.push("");
      }
      return lines.join("\n").trim();
    });

    function cloneKnowledge(value) {
      return JSON.parse(JSON.stringify(value));
    }

    function knowledgeErrorText(data) {
      if (typeof data?.detail === "string") return data.detail;
      if (Array.isArray(data?.detail)) return data.detail.map((item) => item.msg || JSON.stringify(item)).join("；");
      return "未知错误";
    }

    async function loadKnowledge() {
      knowledgeBusy.value = true;
      knowledgeMessage.value = "";
      try {
        const response = await fetch("/api/knowledge/operation");
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(knowledgeErrorText(data));
        knowledgePublished.value = cloneKnowledge(data.published);
        knowledgeDraft.value = cloneKnowledge(data.draft);
        knowledgeHasDraft.value = Boolean(data.has_unpublished_changes);
        knowledgeCategoryKey.value = knowledgeDraft.value.categories[0]?.key || "";
      } catch (error) {
        knowledgeError.value = true;
        knowledgeMessage.value = `加载失败：${error.message}`;
      } finally {
        knowledgeBusy.value = false;
      }
    }

    async function openKnowledgePage() {
      workspacePage.value = "knowledge";
      if (!knowledgePublished.value) await loadKnowledge();
    }

    async function saveKnowledgeDraft(showMessage = true) {
      knowledgeBusy.value = true;
      knowledgeMessage.value = "";
      try {
        const response = await fetch("/api/knowledge/operation/draft", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(knowledgeDraft.value),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(knowledgeErrorText(data));
        knowledgeDraft.value = cloneKnowledge(data.draft);
        knowledgeHasDraft.value = true;
        knowledgeError.value = false;
        if (showMessage) knowledgeMessage.value = "草稿已保存；当前批跑仍使用已发布版本。";
        return true;
      } catch (error) {
        knowledgeError.value = true;
        knowledgeMessage.value = `保存失败：${error.message}`;
        return false;
      } finally {
        knowledgeBusy.value = false;
      }
    }

    async function publishKnowledge() {
      if (!(await saveKnowledgeDraft(false))) return;
      knowledgeBusy.value = true;
      try {
        const response = await fetch("/api/knowledge/operation/publish", { method: "POST" });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(knowledgeErrorText(data));
        knowledgePublished.value = cloneKnowledge(data.published);
        knowledgeDraft.value = cloneKnowledge(data.published);
        knowledgeHasDraft.value = false;
        knowledgeError.value = false;
        knowledgeMessage.value = `已更新来源配置 v${data.published.version}；不会改变已发布的标准包，供打包下一标准版本使用。`;
      } catch (error) {
        knowledgeError.value = true;
        knowledgeMessage.value = `发布失败：${error.message}`;
      } finally {
        knowledgeBusy.value = false;
      }
    }

    async function discardKnowledgeDraft() {
      if (!confirm("确认放弃当前专家经验草稿？")) return;
      knowledgeBusy.value = true;
      try {
        const response = await fetch("/api/knowledge/operation/draft", { method: "DELETE" });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(knowledgeErrorText(data));
        knowledgeDraft.value = cloneKnowledge(data.draft);
        knowledgeHasDraft.value = false;
        knowledgeCategoryKey.value = knowledgeDraft.value.categories[0]?.key || "";
        knowledgeError.value = false;
        knowledgeMessage.value = "草稿已放弃，已恢复到发布版本。";
      } catch (error) {
        knowledgeError.value = true;
        knowledgeMessage.value = `放弃失败：${error.message}`;
      } finally {
        knowledgeBusy.value = false;
      }
    }

    function addKnowledgeCategory() {
      const used = new Set(knowledgeDraft.value.categories.map((category) => category.key));
      let index = knowledgeDraft.value.categories.length + 1;
      while (used.has(`category_${index}`)) index += 1;
      const category = { key: `category_${index}`, name: "新经验类别", description: "", rules: ["请填写一条专家经验。"] };
      knowledgeDraft.value.categories.push(category);
      knowledgeCategoryKey.value = category.key;
    }

    function removeKnowledgeCategory() {
      if (knowledgeDraft.value.categories.length <= 1) {
        alert("专家经验库至少需要保留一个类别。");
        return;
      }
      const category = selectedKnowledgeCategory.value;
      if (!category || !confirm(`确认删除类别“${category.name}”？`)) return;
      const index = knowledgeDraft.value.categories.findIndex((item) => item.key === category.key);
      knowledgeDraft.value.categories.splice(index, 1);
      knowledgeCategoryKey.value = knowledgeDraft.value.categories[Math.max(0, index - 1)]?.key || "";
    }

    function addKnowledgeRule() {
      selectedKnowledgeCategory.value?.rules.push("请填写一条专家经验。");
    }

    function removeKnowledgeRule(index) {
      const category = selectedKnowledgeCategory.value;
      if (!category || category.rules.length <= 1) {
        alert("每个类别至少需要保留一条规则。");
        return;
      }
      category.rules.splice(index, 1);
    }

    function moveKnowledgeRule(index, direction) {
      const rules = selectedKnowledgeCategory.value?.rules;
      if (!rules) return;
      const target = index + direction;
      if (target < 0 || target >= rules.length) return;
      [rules[index], rules[target]] = [rules[target], rules[index]];
    }

    function progressStageRank(progressItem) {
      if (progressItem.status === "done") return 4;
      if (progressItem.module === "结果聚合") return 3;
      if (["模型裁判", "工具调用", "被测模型", "单题评测"].includes(progressItem.module)) return 2;
      if (progressItem.module === "垂域分类") return 1;
      return 0;
    }

    function mergeItemProgress(incoming) {
      appendProgressEvent(incoming);
      const index = incoming.item_index;
      const previous = itemProgress.value[index] || {};
      const previousRank = previous.stage_rank ?? progressStageRank(previous);
      const incomingRank = progressStageRank(incoming);
      const terminal = ["done", "error", "cancelled"].includes(incoming.status);
      const updatedAt = Date.parse(incoming.updated_at || "");
      itemProgress.value = {
        ...itemProgress.value,
        [index]: {
          ...previous,
          ...incoming,
          // Agent Loop 总轮数未知，宏观阶段只前进、不倒退。
          stage_rank: incoming.status === "done"
            ? 4
            : Math.max(previousRank, incomingRank),
          finished_at: terminal
            ? (previous.finished_at || (Number.isFinite(updatedAt) ? updatedAt : Date.now()))
            : previous.finished_at,
        },
      };
    }

    function progressEventKey(incoming) {
      return incoming.sequence != null
        ? `seq:${incoming.sequence}`
        : [
            incoming.updated_at, incoming.module, incoming.event,
            incoming.judge, incoming.round, incoming.message,
          ].join("|");
    }

    function normalizeProgressEvents(rawEvents) {
      return Object.fromEntries(
        Object.entries(rawEvents || {}).map(([index, events]) => [
          index,
          (Array.isArray(events) ? events : []).map((event) => ({
            ...event,
            _key: event._key || progressEventKey(event),
          })),
        ]),
      );
    }

    function appendProgressEvent(incoming) {
      const index = incoming.item_index;
      if (index == null) return;
      const previous = progressEvents.value[index] || [];
      const eventKey = progressEventKey(incoming);
      if (previous.some((entry) => {
        if (incoming.sequence != null && entry.sequence != null) {
          return Number(entry.sequence) === Number(incoming.sequence);
        }
        const previousKey = entry._key || [
          entry.updated_at, entry.module, entry.event,
          entry.judge, entry.round, entry.message,
        ].join("|");
        return previousKey === eventKey;
      })) return;
      progressEvents.value = {
        ...progressEvents.value,
        [index]: [...previous, { ...incoming, _key: eventKey }].slice(-100),
      };
    }

    function progressStageClass(row, stageIndex) {
      if (row.status === "done") return "completed";
      if (stageIndex < row.stageRank) return "completed";
      if (stageIndex === row.stageRank) return ["error", "cancelled"].includes(row.status) ? "error" : "active";
      return "pending";
    }

    function progressDisplay(row) {
      const message = row.message || "排队中";
      const parts = [];
      if (row.judge && !message.includes(row.judge)) parts.push(row.judge);
      const roundLabel = row.round > 0 ? `第${row.round}轮` : "";
      if (roundLabel && !message.includes(roundLabel)) parts.push(roundLabel);
      parts.push(message);
      return parts.join(" · ");
    }

    function progressStageLabel(row) {
      if (row.status === "error") return "失败";
      if (row.status === "cancelled") return "已中断";
      if (row.status === "done") return "完成";
      return progressStages[Math.max(0, Math.min(4, row.stageRank))];
    }

    function progressStatusClass(row) {
      if (row.status === "error") return "status-error";
      if (row.status === "cancelled") return "status-cancelled";
      if (row.status === "done") return "status-done";
      if (row.stageRank === 0) return "status-pending";
      return "status-running";
    }

    function progressMeta(row) {
      const parts = [];
      if (row.judge) parts.push(row.judge);
      if (row.round > 0) parts.push(`第${row.round}轮`);
      return parts.join(" · ");
    }

    function formatProgressEventTime(value) {
      const date = new Date(value || "");
      if (Number.isNaN(date.getTime())) return "--:--:--";
      return date.toLocaleTimeString("zh-CN", {
        hour12: false,
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    }

    function progressEventMeta(event) {
      const parts = [];
      if (event.module) parts.push(event.module);
      if (event.judge) parts.push(event.judge);
      if (Number(event.round || 0) > 0) parts.push(`第${event.round}轮`);
      return parts.join(" · ");
    }

    function progressEventMessage(event) {
      let message = String(event.message || "");
      const prefixes = [
        event.judge,
        Number(event.round || 0) > 0 ? `第${event.round}轮` : "",
        event.module,
      ].filter(Boolean);
      for (const prefix of prefixes) {
        message = message
          .replace(new RegExp(`^${escapeRegExp(prefix)}\\s*[·|｜]\\s*`), "")
          .replace(new RegExp(`^${escapeRegExp(prefix)}\\s*[：:]\\s*`), "");
      }
      return message.trim();
    }

    function hasProgressEventDetails(event) {
      return event?.details && typeof event.details === "object"
        && Object.keys(event.details).length > 0;
    }

    function progressEventDetailSummary(event) {
      if (!hasProgressEventDetails(event)) return "";
      const details = event.details;
      const parts = [];
      if (details["HTTP状态"] != null) parts.push(`HTTP ${details["HTTP状态"]}`);
      if (details["错误类型"]) parts.push(String(details["错误类型"]));
      if (details["服务商请求ID"]) parts.push(`请求ID ${details["服务商请求ID"]}`);
      return parts.join(" · ");
    }

    function progressEventDetailText(event) {
      if (!hasProgressEventDetails(event)) return "";
      return Object.entries(event.details).map(([key, value]) => {
        let formatted;
        if (typeof value === "string") {
          formatted = value;
        } else {
          try {
            formatted = JSON.stringify(value, null, 2);
          } catch (_) {
            formatted = String(value);
          }
        }
        return `${key}: ${formatted}`;
      }).join("\n");
    }

    function escapeRegExp(value) {
      return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function scrollProgressLog(event) {
      if (!event.currentTarget.open) return;
      nextTick(() => {
        const panel = event.currentTarget.querySelector(".progress-log-scroll");
        if (panel) panel.scrollTop = panel.scrollHeight;
      });
    }

    function formatProgressElapsed(seconds, status) {
      if (seconds == null || !Number.isFinite(seconds)) return "—";
      if (["done", "error", "cancelled"].includes(status)) {
        if (seconds < 60) return `${seconds.toFixed(1)}s`;
      }
      const whole = Math.max(0, Math.floor(seconds));
      if (whole < 60) return `${whole}s`;
      return `${Math.floor(whole / 60)}m ${String(whole % 60).padStart(2, "0")}s`;
    }

    function shortRequestId(requestId) {
      if (!requestId) return "等待生成";
      return requestId.length > 12 ? `…${requestId.slice(-11)}` : requestId;
    }

    async function copyRequestId(requestId) {
      if (!requestId) return;
      try {
        await navigator.clipboard.writeText(requestId);
      } catch (_) {}
    }

    const skillTabs = computed(() => {
      const map = new Map();
      results.value.forEach((r) => {
        if (r.error) {
          const failed = map.get("__error__") || { key: "__error__", label: "评估失败", count: 0 };
          failed.count += 1;
          map.set("__error__", failed);
          return;
        }
        if (!r.category) return;
        const key = r.category;
        const displayLabel = key === "operation" ? "任务类" : (r.category_display || key);
        const current = map.get(key) || { key, label: displayLabel, count: 0 };
        current.count += 1;
        map.set(key, current);
      });
      const categories = Array.from(map.values()).sort((a, b) => {
        if (a.key === "__error__") return 1;
        if (b.key === "__error__") return -1;
        return b.count - a.count;
      });
      return [{ key: "", label: "全部结果", count: results.value.length }, ...categories];
    });

    const skillResults = computed(() => {
      if (mode.value === "compare" || !activeSkill.value) return results.value;
      if (activeSkill.value === "__error__") return results.value.filter((r) => r.error);
      return results.value.filter((r) => !r.error && r.category === activeSkill.value);
    });

    const rubricDims = computed(() => {
      const dims = [];
      skillResults.value.forEach((r) => {
        Object.keys(r.rubric || {}).forEach((d) => {
          if (!dims.includes(d)) dims.push(d);
        });
        // 也收集 N/A 维度，确保列始终存在（不同 case 可能 N/A 不同维度）
        (r.na_dimensions || []).forEach((d) => {
          if (!dims.includes(d)) dims.push(d);
        });
      });
      return dims;
    });

    const resultCols = computed(() => {
      const inputCols = mode.value === "operation" && items.value.some(
        item => item.expected_result || item.user_profile_snapshot || item.user_profile_snapshot_attachments
      ) ? [
        { key: "expected_result", label: "预期结果", personalInput: true },
        { key: "user_profile_snapshot", label: "用户预制信息", personalInput: true },
        ...(items.value.some(item => item.user_profile_snapshot_attachments)
          ? [{ key: "user_profile_snapshot_attachments", label: "用户预制附件", personalInput: true }] : []),
      ] : [];
      const contextCols = results.value.some((r) => r.context != null && r.context !== "")
        ? [{ key: "context", label: "背景" }]
        : [];
      if (mode.value === "fact_check") return [
        { key: "item_id", label: "题号（ID）" }, { key: "query", label: "题目" }, ...contextCols,
        { key: "answer", label: "回答" }, { key: "relevance", label: "相关性" }, { key: "truthfulness", label: "真实性" },
        { key: "rationale", label: "综合理由" }, { key: "latency_s", label: "耗时" },
      ];
      const queryImageCols = results.value.some((r) => Number(r.query_image_count || 0) > 0)
        ? [{ key: "query_image_count", label: "用户图片" }]
        : [];
      // 新评估不再生成链路字段；仅在打开含旧链路结果的历史任务时展示兼容列。
      const routeCols = results.value.some((r) =>
        (Array.isArray(r.execution_routes) && r.execution_routes.length)
        || ["detected", "uncertain"].includes(r.route_status))
        ? [{ key: "execution_routes", label: "执行链路" }]
        : [];
      if (mode.value === "compare")
        return [
          { key: "query", label: "题目" },
          ...contextCols,
          { key: "answer_a", label: "回答 A" },
          { key: "answer_b", label: "回答 B" },
          { key: "winner", label: "胜者" },
          { key: "bidirectional_consistent", label: "双向一致" },
          { key: "rationale", label: "理由" },
        { key: "latency_s", label: "耗时" },
        ];
      if (mode.value === "operation")
        if (loadedTaskOptions.value.execution_mode === "extract_only") return [
          { key: "item_id", label: "题号（ID）" }, { key: "query", label: "操作意图" },
          ...contextCols, ...inputCols, { key: "preparation_status", label: "抽帧状态" },
          { key: "frame_count", label: "抽帧张数" }, { key: "frame_set_id", label: "抽帧版本" },
          { key: "evaluation_status", label: "评估状态" }, { key: "duration_s", label: "耗时（秒）" },
        ];
      if (mode.value === "operation")
        return [
          { key: "item_id", label: "题号（ID）" },
          { key: "query", label: "操作意图" },
          ...queryImageCols,
          ...contextCols,
          ...inputCols,
          { key: "answer", label: "Agent 自述" },
          { key: "frame_count", label: "抽帧张数" },
          ...routeCols,
          { key: "correctness", label: "完成判定" },
          { key: "issue_types", label: "问题类型" },
          { key: "need_review_cate", label: "需复核类别" },
          { key: "card_presence", label: "是否挂卡" },
          { key: "card_types", label: "卡片类型" },
          { key: "card_suitability", label: "卡片合适判断" },
          { key: "card_suitability_reason", label: "卡片合适判断原因" },
          { key: "is_low_level", label: "是否低级" },
          { key: "total", label: "总分" },
          ...rubricDims.value.map((d) => ({ key: `rubric:${d}`, label: d, rubricDim: d })),
          ...(results.value.some(r => r.personalization) ? [
            { key: "personalization_overall", label: "个性化综合评估" },
            { key: "local_source_citation", label: "有据可依-本机来源" },
            { key: "local_source_citation_reason", label: "理由_有据可依-本机来源", personal: "local_source_citation", reason: true },
            { key: "satisfaction", label: "个性化满足度", personal: "satisfaction" },
            { key: "satisfaction_reason", label: "理由_个性化满足度", personal: "satisfaction", reason: true },
            { key: "privacy", label: "隐私保护", personal: "privacy" },
            { key: "privacy_reason", label: "理由_隐私保护", personal: "privacy", reason: true },
          ] : []),
          { key: "arbitrated", label: "仲裁" },
          { key: "rationale", label: "步骤与证据" },
          { key: "latency_s", label: "耗时" },
        ];
      if (mode.value === "rich_content")
        return [
          { key: "item_id", label: "题号（ID）" },
          { key: "query", label: "Query" },
          ...contextCols,
          { key: "category_display", label: "垂域" },
          { key: "answer_text", label: "answer_text" },
          { key: "card_presence", label: "是否有卡片" },
          { key: "card_count", label: "卡片数量" },
          { key: "card_types", label: "卡片种类" },
          { key: "card_contents", label: "卡片内容" },
          { key: "superlink_presence", label: "Superlink是否存在" },
          { key: "superlink_count", label: "Superlink数量" },
          { key: "superlink_texts", label: "Superlink文字" },
          { key: "card_suitability", label: "卡片是否合适" },
          { key: "card_suitability_reason", label: "卡片不合适原因" },
          { key: "superlink_suitability", label: "Superlink是否合适" },
          { key: "superlink_suitability_reason", label: "Superlink不合适原因" },
          { key: "answer_coverage", label: "回答覆盖" },
          { key: "needs_review", label: "需人工复核" },
          { key: "review_reason", label: "复核原因" },
          { key: "problem_solved", label: "是否解决用户问题" },
          { key: "problem_solved_reason", label: "评价原因" },
          { key: "answer_issues", label: "回答内容问题" },
          { key: "rationale", label: "识别结论" },
          { key: "latency_s", label: "耗时" },
        ];
      if (mode.value === "rich_content_quality")
        return [
          { key: "item_id", label: "题号（ID）" },
          { key: "query", label: "Query" },
          ...contextCols,
          { key: "category_display", label: "垂域" },
          { key: "answer", label: "回答" },
          { key: "card_presence", label: "挂卡" },
          { key: "card_count", label: "挂卡数" },
          { key: "card_types", label: "挂卡类型" },
          { key: "card_contents", label: "挂卡内容" },
          { key: "card_suitability", label: "挂卡适配性" },
          { key: "card_suitability_score", label: "适配分" },
          { key: "superlink_presence", label: "Superlink" },
          { key: "superlink_count", label: "链接数" },
          { key: "superlink_texts", label: "链接文字" },
          { key: "answer_coverage", label: "回答覆盖" },
          { key: "correctness", label: "判定" },
          { key: "total", label: "总分" },
          ...rubricDims.value.map((d) => ({ key: `rubric:${d}`, label: d, rubricDim: d })),
          { key: "used_search", label: "联网" },
          { key: "truncated", label: "截断" },
          { key: "arbitrated", label: "仲裁" },
          { key: "top_issue_1_dim", label: "首要问题维度" },
          { key: "top_issue_2_dim", label: "次要问题维度" },
          { key: "top_issue_3_dim", label: "第三问题维度" },
          { key: "top_issues_desc", label: "问题描述" },
          { key: "needs_review", label: "需人工复核" },
          { key: "rationale", label: "理由" },
          { key: "latency_s", label: "耗时" },
        ];
      const dims = rubricDims.value.map((d) => ({ key: `rubric:${d}`, label: d, rubricDim: d }));
      return [
        { key: "item_id", label: "题号（ID）" },
        { key: "query", label: "题目" },
        ...contextCols,
        { key: mode.value === "online" ? "generated_answer" : "answer", label: mode.value === "online" ? "生成回答" : "回答" },
        { key: "correctness", label: "判定" },
        { key: "total", label: "总分" },
        ...dims,
        { key: "used_search", label: "联网" },
        { key: "truncated", label: "截断" },
        { key: "arbitrated", label: "仲裁" },
        { key: "agree", label: "与真值" },
        { key: "top_issue_1_dim", label: "首要问题维度" },
        { key: "top_issue_2_dim", label: "次要问题维度" },
        { key: "top_issue_3_dim", label: "第三问题维度" },
        { key: "top_issues_desc", label: "问题描述" },
        { key: "rationale", label: "理由" },
        { key: "latency_s", label: "耗时" },
      ];
    });

    function columnWidth(c) {
      const compact = c.rubricDim
        || [
          "correctness", "winner", "total", "used_search", "truncated", "arbitrated", "relevance", "truthfulness",
          "agree", "latency_s", "bidirectional_consistent", "is_low_level", "frame_count",
          "execution_routes",
          "card_presence", "card_count", "superlink_presence",
          "superlink_count", "answer_coverage", "needs_review", "problem_solved",
        ].includes(c.key);
      const textColumn = c.personalInput || ["query", "context", "answer", "answer_text", "generated_answer", "answer_a", "answer_b", "rationale", "top_issues_desc", "answer_issues", "problem_solved_reason"].includes(c.key);
      let minWidth = compact ? 80 : textColumn ? 150 : 96;
      let maxWidth = compact ? 120 : c.key === "rationale" ? 380 : textColumn ? 320 : 200;
      if (c.key === "item_id") {
        minWidth = 110;
        maxWidth = 160;
      } else if (c.key === "query" && mode.value === "operation") {
        minWidth = 140;
        maxWidth = 240;
      } else if (c.key === "query_image_count") {
        minWidth = 132;
      }
      const visualLength = (value) => Array.from(String(value ?? "")).reduce(
        (sum, char) => sum + (char.charCodeAt(0) > 255 ? 2 : 1),
        0,
      );
      const sampleLengths = skillResults.value
        .slice(0, 200)
        .map((result) => visualLength(cell(result, c)))
        .sort((a, b) => a - b);
      const representativeIndex = Math.max(0, Math.ceil(sampleLengths.length * 0.8) - 1);
      const representativeLength = sampleLengths[representativeIndex] || 1;
      const desired = (Math.max(visualLength(c.label), representativeLength) * 7) + 28;
      return Math.max(minWidth, Math.min(maxWidth, desired));
    }

    const resultActionWidths = { video: 120, frames: 152, trace: 132, rerun: 80 };
    const showResourceColumns = computed(() => isVideoMode.value && !isOperationBatch.value);
    const resultTableWidth = computed(
      () => 42 + 48 + resultCols.value.reduce((sum, c) => sum + columnWidth(c), 0)
        + (showResourceColumns.value ? resultActionWidths.video + resultActionWidths.frames + resultActionWidths.trace : 0)
        + resultActionWidths.rerun
    );

    function isFrozenResultColumn(column) {
      return mode.value === "operation" && ["item_id", "query"].includes(column.key);
    }

    function frozenResultColumnStyle(column, columnIndex) {
      if (!isFrozenResultColumn(column)) return {};
      const left = 42 + 48 + resultCols.value
        .slice(0, columnIndex)
        .reduce((sum, previous) => sum + columnWidth(previous), 0);
      return { left: `${left}px` };
    }

    const filteredResults = computed(() => {
      const q = resultQuery.value.trim().toLowerCase();
      if (mode.value === "fact_check") return results.value.filter((r) => {
        if (correctnessFilter.value && r.truthfulness !== correctnessFilter.value) return false;
        if (problemDimFilter.value && r.relevance !== problemDimFilter.value) return false;
        return !q || [r.item_id, r.query, r.context, r.answer, r.rationale, r.error,
          ...(r.facts || []).map((fact) => `${fact.fact} ${fact.reason} ${factReasonLabels[fact.reason_code] || ""}`),
        ].join(" ").toLowerCase().includes(q);
      });
      if (isMultiGroupMode.value) {
        return results.value.filter((result) => {
          const groupResults = result.group_results || [];
          if (correctnessFilter.value && !groupResults.some(
            (group) => group.correctness === correctnessFilter.value,
          )) return false;
          const searchable = [
            result.case_id,
            result.query,
            ...(result.alignment_warnings || []),
            ...groupResults.flatMap((group) => [
              group.group_name,
              group.item_id,
              group.query,
              group.correctness,
              ...(group.issue_types || []),
              ...(group.execution_routes || []),
              group.rationale,
              group.error,
            ]),
          ].join(" ").toLowerCase();
          return !q || searchable.includes(q);
        });
      }
      const threshold = (summary.value && summary.value.by_skill && summary.value.by_skill.threshold) || 2;
      const rows = skillResults.value.filter((r) => {
        if (correctnessFilter.value && r.correctness !== correctnessFilter.value) return false;
        if (problemDimFilter.value && (r.rubric || {})[problemDimFilter.value] > threshold) return false;
        if (problemDimFilter.value && (r.rubric || {})[problemDimFilter.value] == null) return false;
        if (q && !`${r.item_id || ""} ${resultConversationMeta(r, items.value)?.id || ""} ${r.query || ""} ${r.context || ""} ${r.answer || ""} ${r.answer_text || ""} ${(r.execution_routes || []).join(" ")} ${r.route_rationale || ""} ${(r.issue_types || []).join(" ")} ${(r.card_contents || []).join(" ")} ${(r.superlink_texts || []).join(" ")} ${r.rationale || ""} ${r.error || ""}`.toLowerCase().includes(q)) return false;
        return true;
      });
      return isSingleApiDataset.value
        ? rows.sort((left, right) => compareItemIds(left.item_id, right.item_id))
        : rows;
    });

    const resultPages = computed(() => buildResultPages(
      filteredResults.value, resultPageSize.value, items.value,
      mode.value === "operation" && !isMultiGroupMode.value,
    ));
    const pageCount = computed(() => resultPages.value.length);
    const currentResultPage = computed(() => {
      const safePage = Math.min(resultPage.value, pageCount.value);
      return resultPages.value[Math.max(0, safePage - 1)];
    });
    const pagedResults = computed(() => currentResultPage.value.rows);
    const resultPageOffset = computed(() => currentResultPage.value.offset);
    watch(taskId, () => { expandedQuery.value = null; });
    watch(pagedResults, rows => {
      if (!rows.some(r => r.index === expandedQuery.value)) expandedQuery.value = null;
    });
    function toggleQuery(row) {
      detailTab.value = 0;
      expandedQuery.value = expandedQuery.value === row.index ? null : row.index;
    }
    function moveQuery(position) {
      const page = resultPages.value.find(p => position >= p.offset && position < p.offset + p.rows.length);
      if (!page) return;
      resultPage.value = resultPages.value.indexOf(page) + 1;
      expandedQuery.value = page.rows[position - page.offset].index;
      nextTick(() => resultBrowser.value?.querySelector(".query-detail-link[aria-expanded=true]")
        ?.scrollIntoView({ block: "start", inline: "nearest" }));
    }
    const hasConversationResults = computed(() => mode.value === "operation" && !isMultiGroupMode.value
      && filteredResults.value.some(result => resultConversationMeta(result, items.value)));
    function resultConversationHeading(result) {
      return currentResultPage.value.headings.get(result);
    }
    function resultTurnLabel(result) {
      if (mode.value !== "operation" || isMultiGroupMode.value) return "";
      const conversation = resultConversationMeta(result, items.value);
      return conversation ? `第 ${conversation.turnIndex} / ${conversation.turnCount} 轮` : "";
    }
    const multiGroupColumns = computed(() => {
      const configured = loadedTaskOptions.value?.operation_groups
        || groupAlignment.value?.groups
        || [];
      if (configured.length) return configured;
      const map = new Map();
      results.value.forEach((result) => (result.group_results || []).forEach((group) => {
        if (!map.has(group.group_id)) map.set(group.group_id, {
          group_id: group.group_id,
          group_name: group.group_name || group.group_id,
          group_role: group.group_role || "experiment",
          dataset_name: group.dataset_name || "",
        });
      }));
      return [...map.values()];
    });
    function multiGroupResult(result, groupId) {
      return (result.group_results || []).find((group) => group.group_id === groupId) || null;
    }
    function displayArray(value) {
      return Array.isArray(value) ? (value.length ? value.join("；") : "—") : (value || "—");
    }
    function groupRoleLabel(value) {
      return value === "control" ? "对照组" : "实验组";
    }
    const selectedRerunCount = computed(() => selectedRerunIndices.value.size);
    const activeTaskItemCount = computed(() => items.value.filter(item => item?.dataset_status !== "excluded").length);
    const selectedVersionItemCount = computed(() => [...selectedRerunIndices.value].filter(index => (
      Number.isInteger(index) && index >= 0 && index < items.value.length
      && items.value[index]?.dataset_status !== "excluded"
    )).length);
    const unfinishedRerunRows = computed(() => {
      if (!taskId.value || running.value) return [];
      const resultIndexes = new Set(
        results.value
          .map((result) => Number(result?.index))
          .filter((index) => Number.isInteger(index) && index >= 0),
      );
      return items.value
        .map((item, index) => ({ item, index }))
        .filter(({ item, index }) => (
          item?.dataset_status !== "excluded" && !resultIndexes.has(index)
        ))
        .map(({ item, index }) => {
          const current = itemProgress.value[index] || {};
          const status = String(current.status || "").toLowerCase();
          return {
            index,
            item_id: item?.id || item?.item_id || item?.case_id || `q${index}`,
            query: item?.query || item?.question || "",
            status,
            status_label: status === "cancelled"
              ? "已取消"
              : ["error", "failed"].includes(status)
                ? "评估失败"
                : "未完成",
            message: current.message || (
              status === "cancelled" ? "任务已手动中断" : "本条目尚未产生评估结果"
            ),
          };
        });
    });
    const allPagedResultsSelected = computed(() => {
      const indexes = pagedResults.value
        .map((result) => Number(result.index))
        .filter((index) => Number.isInteger(index) && index >= 0);
      return indexes.length > 0 && indexes.every(
        (index) => selectedRerunIndices.value.has(index),
      );
    });

    const fallbackStat = computed(() => {
      const bs = summary.value && summary.value.by_skill;
      if (!bs || !bs.overview) return null;
      const total = bs.overview.reduce((s, r) => s + (r.n_items || 0), 0);
      const fbCount = bs.overview.reduce((s, r) => s + (r.fallback_count || 0), 0);
      return { total, fbCount, rate: total ? fbCount / total : 0 };
    });

    function selectSkill(key) {
      activeSkill.value = key;
      problemDimFilter.value = "";
      resultPage.value = 1;
      progressPage.value = 1;
    }
    function drillDownDimension(skill, dimension) {
      activeSkill.value = skill;
      problemDimFilter.value = dimension;
      correctnessFilter.value = "";
      resultPage.value = 1;
      nextTick(() => resultBrowser.value && resultBrowser.value.scrollIntoView({ behavior: "smooth", block: "start" }));
    }
    function clearDimensionDrillDown() {
      problemDimFilter.value = "";
      resultPage.value = 1;
    }
    function resetResultPage() {
      resultPage.value = 1;
    }

    function paginationPages(current, total) {
      if (total <= 7) return Array.from({ length: total }, (_, index) => index + 1);
      const pages = new Set([1, total]);
      for (let page = Math.max(2, current - 1); page <= Math.min(total - 1, current + 1); page += 1) {
        pages.add(page);
      }
      const sorted = [...pages].sort((a, b) => a - b);
      const result = [];
      sorted.forEach((page, index) => {
        if (index > 0 && page - sorted[index - 1] > 1) result.push(`ellipsis-${page}`);
        result.push(page);
      });
      return result;
    }

    function setTablePage(kind, requestedPage) {
      const configs = {
        result: [resultPage, pageCount, resultJumpPage],
        operation: [opPage, opPageCount, opJumpPage],
        preview: [previewPage, previewPageCount, previewJumpPage],
        progress: [progressPage, progressPageCount, progressJumpPage],
        history: [historyPage, historyPageCount, historyJumpPage],
      };
      const config = configs[kind];
      if (!config || requestedPage === "" || requestedPage == null) return;
      const [pageRef, countRef, jumpRef] = config;
      const page = Math.trunc(Number(requestedPage));
      if (!Number.isFinite(page)) return;
      const nextPage = Math.min(countRef.value, Math.max(1, page));
      const changed = pageRef.value !== nextPage;
      pageRef.value = nextPage;
      jumpRef.value = "";
      if (kind === "history" && changed) loadHistory();
    }

    function changePage(delta) {
      setTablePage("result", resultPage.value + delta);
    }
    function changeOpPage(delta) {
      setTablePage("operation", opPage.value + delta);
    }
    function changePreviewPage(delta) {
      setTablePage("preview", previewPage.value + delta);
    }
    function changeProgressPage(delta) {
      setTablePage("progress", progressPage.value + delta);
    }
    function setProgressView(view) {
      progressView.value = view === "rerun" && hasRerunProgress.value
        ? "rerun"
        : "all";
      progressPage.value = 1;
      progressJumpPage.value = "";
    }
    function changeHistoryPage(delta) {
      setTablePage("history", historyPage.value + delta);
    }
    function jumpTablePage(kind) {
      const jumpValues = {
        result: resultJumpPage.value,
        operation: opJumpPage.value,
        preview: previewJumpPage.value,
        progress: progressJumpPage.value,
        history: historyJumpPage.value,
      };
      setTablePage(kind, jumpValues[kind]);
    }

    function changeResultPageSize() {
      if (![10, 20, 50].includes(resultPageSize.value)) resultPageSize.value = 10;
      resultPage.value = 1;
      resultJumpPage.value = "";
    }

    function changeHistoryPageSize() {
      if (![10, 20, 50].includes(historyPageSize.value)) historyPageSize.value = 10;
      historyPage.value = 1;
      historyJumpPage.value = "";
      loadHistory();
    }

    function trunc(v) {
      if (v == null) return "";
      const s = String(v);
      return s.length > 50 ? s.slice(0, 50) + "…" : s;
    }

    function defaultJudgeSelection(targetMode) {
      if (["single", "fact_check", "operation", "operation_multi_group", "rich_content"].includes(targetMode)) {
        const endUserJudge = terminalUserJudge();
        if (endUserJudge) return [endUserJudge.name];
      }
      if (targetMode === "rich_content_quality") {
        // 综合评测：挂卡识别默认用第一位裁判，回答评测默认选所有非产品专家
        visualJudge.value = judges.value.length ? judges.value[0].name : "";
        const rubricJudges = judges.value
          .filter((j) => j.persona !== "product_expert")
          .map((j) => j.name);
        return rubricJudges.length ? rubricJudges : (judges.value.length ? [judges.value[0].name] : []);
      }
      return judges.value.length ? [judges.value[0].name] : [];
    }

    function terminalUserJudge() {
      return judges.value.find(
        (judge) => String(judge.display || "").trim() === "终端用户",
      ) || judges.value.find((judge) => judge.persona === "end_user");
    }

    function disconnectSSE() {
      if (activeEventSource) {
        activeEventSource.close();
        activeEventSource = null;
      }
    }

    function resetEvaluationView() {
      disconnectSSE();
      if (taskId.value && isOperationBatch.value && submitMode.value !== "append") restoreBatchDefaults();
      taskId.value = "";
      loadedTaskOptions.value = {};
      versionPanelOpen.value = false;
      versionMode.value = "evaluate_only";
      versionName.value = "";
      versionScope.value = "all";
      running.value = false;
      progress.value = 0;
      total.value = 0;
      results.value = [];
      summary.value = null;
      itemProgress.value = {};
      progressEvents.value = {};
      barChartRefs.value = [];
      activeSkill.value = "";
      resultQuery.value = "";
      correctnessFilter.value = "";
      problemDimFilter.value = "";
      resultPage.value = 1;
      progressPage.value = 1;
      runError.value = "";
      eventCursor.value = 0;
      runKind.value = "initial";
      rerunProgress.value = 0;
      rerunTotal.value = 0;
      rerunProgressIndices.value = [];
      progressView.value = "all";
      selectedRerunIndices.value = new Set();
      clearAppendConflictPreview();
    }

    function switchMode(k) {
      if (k === mode.value) return;
      resetFactInputState();
      resetEvaluationView();
      mode.value = k;
      selectedJudges.value = defaultJudgeSelection(k);
      items.value = [];
      previewPage.value = 1;
      progressPage.value = 1;
      errors.value = [];
      text.value = "";
      fileText.value = "";
      isJsonl.value = false;
      datasetName.value = "";
      datasetImportSummary.value = null;
      datasetImportWarnings.value = [];
      importedDatasetSelections.value = {};
      importedPreviewPage.value = 1;
      groupAlignment.value = null;
      submitMode.value = "create";
      appendTargetTaskId.value = "";
      appendTargetMeta.value = null;
      if (["operation", "rich_content", "rich_content_quality"].includes(k)) {
        releaseAllQueryImagePreviews();
        opItems.value = [newOpItem()];
        opPage.value = 1;
        opJumpPage.value = "";
      }
      if (k === "operation_multi_group") {
        operationGroupSequence = 0;
        operationGroups.value = [newOperationGroup("control"), newOperationGroup("experiment")];
      }
    }

    function evaluationPageForMode(key) {
      return ["single", "fact_check"].includes(key) ? key : "evaluation";
    }

    function openEvaluationPage(key) {
      if (evaluationPageForMode(key) !== "evaluation" || evaluationPageForMode(mode.value) !== "evaluation") switchMode(key);
      workspacePage.value = evaluationPageForMode(key);
    }

    function openOperationPage(page) {
      if (page === "comparison") return openComparisonPage();
      if (page === "operation-versions") return openOperationVersions();
      if (page === "knowledge") return openKnowledgePage();
      openEvaluationPage("operation");
    }

    function onFile(e) {
      const f = e.target.files[0];
      if (!f) return;
      const inputMode = mode.value;
      resetEvaluationView();
      datasetName.value = f.name || "";
      const r = new FileReader();
      r.onload = () => {
        if (mode.value !== inputMode) return;
        fileText.value = r.result;
        text.value = r.result;
        isJsonl.value = true;
      };
      r.readAsText(f, "utf-8");
    }

    function resetFactInputState(source = "") {
      factInputRevision.value += 1;
      factInputSource.value = source;
      factInputLoading.value = false;
      factInputError.value = "";
      factParsedPaste.value = null;
    }

    function replaceFactInput(source = "", filename = "", pasted = "") {
      resetEvaluationView();
      resetFactInputState(source);
      datasetName.value = filename;
      text.value = pasted;
      items.value = [];
      errors.value = [];
      previewPage.value = 1;
      previewJumpPage.value = "";
    }

    async function parseFactInput(readText, field) {
      const revision = ++factInputRevision.value;
      const isCurrent = () => mode.value === "fact_check" && factInputRevision.value === revision;
      factInputLoading.value = true;
      factInputError.value = "";
      try {
        const raw = await readText();
        if (!isCurrent()) return false;
        const r = await fetch("/api/parse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: "fact_check", [field]: raw }),
        });
        const data = await r.json();
        if (!isCurrent()) return false;
        if (!r.ok) throw new Error(providerApiErrorText(data, `HTTP ${r.status}`));
        items.value = data.items || [];
        errors.value = data.errors || [];
        previewPage.value = 1;
        previewJumpPage.value = "";
        if (factInputSource.value === "paste") factParsedPaste.value = raw;
        if (!items.value.length) factInputError.value = "没有可评估的数据，请检查输入。";
        return items.value.length > 0;
      } catch (error) {
        if (isCurrent()) factInputError.value = `解析失败：${error?.message || "未知错误"}`;
        return false;
      } finally {
        if (isCurrent()) factInputLoading.value = false;
      }
    }

    function importFactFile(event) {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      if (factPastePanel.value) factPastePanel.value.open = false;
      replaceFactInput("file", file.name);
      return parseFactInput(() => file.text(), /\.jsonl$/i.test(file.name) ? "jsonl" : "text");
    }

    function onFactPasteInput(event) {
      if (factInputSource.value !== "paste" || taskId.value) {
        replaceFactInput("paste", "", event.target.value);
      } else {
        resetFactInputState("paste");
        items.value = [];
        errors.value = [];
      }
    }

    function parseFactPaste() {
      const pasted = text.value;
      return parseFactInput(() => pasted, "text");
    }

    async function openFactPreview(entry) {
      factPreviewEntry.value = entry;
      await nextTick();
      factPreviewDialog.value?.showModal();
    }

    // —— 任务类（录屏）评测：逐题卡片（query + 可选用户图片/context + 视频 + 可选 agent 自述）——
    function newOpItem() {
      return {
        _uiKey: ++opItemSequence,
        id: "",
        query: "",
        queryImages: [],
        user_profile_snapshot: "",
        user_profile_snapshot_attachments: "",
        expected_result: "",
        picture_path: "", picture_obs_url: "",
        answerUploading: false, answerUploadError: "",
        queryImageName: "",
        queryImagePreview: "",
        queryImageUploading: false,
        queryImageError: "",
        attachmentUrlDomain: "",
        attachmentUrlIp: "",
        context: "",
        category: "",
        videoName: "",
        videoPath: "",
        frames: [],
        frameCount: 0,
        duration: 0,
        answer: "",
        taskStartTime: null,
        taskEndTime: null,
        contentStartTime: null,
        contentEndTime: null,
        sourceLine: null,
        sourceData: null,
        uploading: false,
        uploadError: "",
      };
    }
    function formatOptionalTaskTime(value, boundary) {
      return Number.isFinite(value)
        ? `${value} 秒`
        : `未设置（使用默认${boundary}时间）`;
    }
    function formatAttachmentUrls(item) {
      const domain = String(item?.attachmentUrlDomain || "").trim();
      const ip = String(item?.attachmentUrlIp || "").trim();
      if (!domain && !ip) return "未提供附件图片链接";
      return `attachment_url_domain：${domain || "未提供"}；attachment_url_ip：${ip || "未提供"}（同一张图片，域名优先、IP 备用）`;
    }
    function releaseQueryImagePreviews(item) {
      const url = item?.queryImagePreview;
      if (String(url || "").startsWith("blob:")) URL.revokeObjectURL(url);
    }
    function releaseAllQueryImagePreviews() {
      opItems.value.forEach(releaseQueryImagePreviews);
    }
    function addOpItem() {
      opItems.value.push(newOpItem());
      opPage.value = Math.ceil(opItems.value.length / opPageSize);
      opJumpPage.value = "";
    }
    function removeOpItem(i) {
      if (opItems.value.length <= 1) return;
      releaseQueryImagePreviews(opItems.value[i]);
      opItems.value.splice(i, 1);
      opPage.value = Math.min(opPage.value, Math.max(1, Math.ceil(opItems.value.length / opPageSize)));
      opJumpPage.value = "";
    }
    async function uploadVideo(i, file) {
      const it = opItems.value[i];
      if (!file) return;
      if (file.size > 20 * 1024 * 1024) { it.uploadError = "视频超过 20MB 限制"; return; }
      it.uploading = true; it.uploadError = "";
      const fd = new FormData(); fd.append("file", file);
      try {
        const params = new URLSearchParams({ mode: mode.value });
        if (mode.value === "operation" && selectedKeyframeVersion.value) {
          params.set("keyframe_version", selectedKeyframeVersion.value);
        }
        const r = await fetch(`/api/upload/video?${params}`, { method: "POST", body: fd });
        if (!r.ok) { it.uploadError = "上传失败 " + r.status; return; }
        const d = await r.json();
        it.videoName = file.name;
        it.videoPath = d.video_path;
        it.frames = d.frames || [];
        it.frameCount = d.frame_count || 0;
        it.duration = d.duration || 0;
      } catch (e) {
        it.uploadError = "上传出错：" + e;
      } finally {
        it.uploading = false;
      }
    }
    function onOpVideo(e, i) { uploadVideo(i, e.target.files[0]); e.target.value = ""; }
    async function uploadAnswerImage(event, it) {
      const file = event.target.files[0];
      event.target.value = "";
      if (!file || it.answerUploading) return;
      it.answerUploading = true;
      it.answerUploadError = "";
      try {
        if (file.size > 10 * 1024 * 1024) throw new Error("回答长图超过 10MB 限制");
        const body = new FormData();
        body.append("file", file);
        const response = await fetch("/api/upload/query-image", { method: "POST", body });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(providerApiErrorText(data, "回答长图上传失败"));
        it.picture_path = data.query_image_path;
        it.picture_obs_url = "";
      } catch (error) {
        it.answerUploadError = error?.message || String(error);
      } finally {
        it.answerUploading = false;
      }
    }
    async function uploadQueryImage(i, file) {
      const it = opItems.value[i];
      if (!file || it.queryImageUploading) return;
      if (file.size > 10 * 1024 * 1024) {
        it.queryImageError = "图片超过 10MB 限制";
        return;
      }
      it.queryImageUploading = true;
      it.queryImageError = "";
      const fd = new FormData();
      fd.append("file", file);
      try {
        const response = await fetch("/api/upload/query-image", { method: "POST", body: fd });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(providerApiErrorText(data, `上传失败 ${response.status}`));
        releaseQueryImagePreviews(it);
        it.queryImages = [data.query_image_path];
        it.queryImageName = data.filename || file.name;
        it.queryImagePreview = URL.createObjectURL(file);
      } catch (error) {
        it.queryImageError = error?.message || String(error);
      } finally {
        it.queryImageUploading = false;
      }
    }
    function onQueryImage(e, i) {
      uploadQueryImage(i, e.target.files[0]);
      e.target.value = "";
    }
    function removeQueryImage(i) {
      const it = opItems.value[i];
      releaseQueryImagePreviews(it);
      it.queryImages = [];
      it.attachmentUrlDomain = "";
      it.attachmentUrlIp = "";
      it.queryImageName = "";
      it.queryImagePreview = "";
      it.queryImageError = "";
    }
    function onOpDrop(e, i) {
      e.preventDefault();
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) uploadVideo(i, f);
    }

    async function onOpManifestFile(e) {
      const file = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!file) return;
      resetEvaluationView();
      datasetName.value = file.name || "";
      opPreparing.value = true;
      errors.value = [];
      datasetImportSummary.value = null;
      datasetImportWarnings.value = [];
      importedDatasetSelections.value = {};
      importedPreviewPage.value = 1;
      items.value = [];
      releaseAllQueryImagePreviews();
      opItems.value = [newOpItem()];
      opPage.value = 1;
      opJumpPage.value = "";
      let importedSuccessfully = false;
      try {
        const parsed = await parseOperationDatasetFile(file);
        const importErrors = [...(parsed.errors || [])];
        if (!(parsed.items || []).length) {
          errors.value = importErrors.length ? importErrors : ["数据集中没有可导入的数据"];
          return;
        }

        errors.value = importErrors;
        datasetImportSummary.value = parsed.summary || null;
        datasetImportWarnings.value = parsed.warnings || [];
        const imported = parsed.items || [];
        if (imported.length) {
          items.value = imported;
          opItems.value = imported.map((item) => {
            const queryImages = Array.isArray(item.query_images) ? [...item.query_images] : [];
            return {
              ...newOpItem(),
              id: item.id || "",
              query: item.query || "",
              queryImages,
              queryImageName: queryImages.map((path) => String(path || "").split(/[\\/]/).pop()).join("、"),
              attachmentUrlDomain: String(item.attachment_url_domain ?? item.source_data?.attachment_url_domain ?? ""),
              attachmentUrlIp: String(item.attachment_url_ip ?? item.source_data?.attachment_url_ip ?? ""),
              context: item.context || "",
              user_profile_snapshot: item.user_profile_snapshot,
              user_profile_snapshot_attachments: item.user_profile_snapshot_attachments,
              expected_result: item.expected_result,
              picture_path: item.picture_path, picture_obs_url: item.picture_obs_url,
              category: item.category === "default" ? "" : (item.category || ""),
              videoName: String(item.video_path || "").split(/[\\/]/).pop(),
              videoPath: item.video_path || "",
              answer: (mode.value === "rich_content" || mode.value === "rich_content_quality") ? (item.answer_text || "") : (item.answer || ""),
              taskStartTime: item.task_start_time ?? null,
              taskEndTime: item.task_end_time ?? null,
              contentStartTime: item.content_start_time ?? null,
              contentEndTime: item.content_end_time ?? null,
              sourceLine: item.source_line ?? null,
              sourceData: item.source_data || null,
              turns: item.turns || [],
              caseId: item.case_id ?? "",
              conversationId: item.conversation_id || "",
              sessionGroup: item.session_group ?? item.source_data?.session_group ?? "",
              turnIndex: item.turn_index ?? null,
              turnCount: item.turn_count ?? null,
              evaluationScope: item.evaluation_scope || "",
              inputError: item.input_error || "",
              inputWarnings: item.input_warnings || [],
            };
          });
          importedDatasetSelections.value = Object.fromEntries(
            opItems.value.map((item, index) => [String(index), true]),
          );
          importedPreviewPage.value = 1;
          opPage.value = 1;
          importedSuccessfully = true;
        }
      } catch (error) {
        errors.value = ["批量导入失败：" + (error?.message || String(error))];
      } finally {
        opPreparing.value = false;
      }
      if (
        importedSuccessfully
        && mode.value === "operation"
        && submitMode.value === "append"
        && selectedAppendTarget.value
      ) {
        await submit(false, true);
      }
    }

    function setImportedPreviewPage(requestedPage) {
      const page = Math.trunc(Number(requestedPage));
      if (!Number.isFinite(page)) return;
      importedPreviewPage.value = Math.min(
        importedPreviewPageCount.value,
        Math.max(1, page),
      );
    }

    function setAllImportedDatasetSelections(selected) {
      importedDatasetSelections.value = Object.fromEntries(
        importedDatasetPreviewRows.value.map(
          (row) => [String(row.incoming_position), Boolean(selected)],
        ),
      );
    }

    function clearImportedOperationDataset() {
      resetEvaluationView();
      releaseAllQueryImagePreviews();
      items.value = [];
      opItems.value = [newOpItem()];
      datasetName.value = "";
      datasetImportSummary.value = null;
      datasetImportWarnings.value = [];
      importedDatasetSelections.value = {};
      importedPreviewPage.value = 1;
      opPage.value = 1;
      opJumpPage.value = "";
      errors.value = [];
    }

    function operationDatasetStem(filename) {
      return String(filename || "").replace(/\.(jsonl|csv|xlsx|xlsm|xls)$/i, "");
    }

    function importWarningIds(warnings, limit = 10) {
      return (warnings || [])
        .slice(0, limit)
        .map((warning) => warning?.id || `第${warning?.["输入行号"] || "?"}行`)
        .join("、");
    }

    function isOperationTableFile(file) {
      return /\.(csv|xlsx|xlsm|xls)$/i.test(file?.name || "");
    }

    async function parseOperationDatasetFile(file) {
      let response;
      if (isOperationTableFile(file)) {
        const body = new FormData();
        body.append("file", file);
        response = await fetch("/api/operation/import-table", {
          method: "POST",
          body,
        });
      } else {
        const content = await file.text();
        response = await fetch("/api/parse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: "operation", jsonl: content }),
        });
        const parsed = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(providerApiErrorText(parsed, "JSONL 解析请求失败"));
        return {
          ...parsed,
          jsonl: content,
          warnings: [],
          summary: {
            filename: file.name || "",
            format: "JSONL",
            sheet: null,
            source_rows: content.split(/\r?\n/).filter((line) => line.trim()).length,
            imported_rows: parsed.count || 0,
            warning_rows: 0,
            missing_video_rows: 0,
            ignored_empty_rows: 0,
          },
        };
      }
      const parsed = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(providerApiErrorText(parsed, "表格解析请求失败"));
      return parsed;
    }

    function addOperationGroup() {
      operationGroups.value.push(newOperationGroup("experiment"));
      groupAlignment.value = null;
    }

    function removeOperationGroup(index) {
      if (operationGroups.value.length <= 2) return;
      operationGroups.value.splice(index, 1);
      groupAlignment.value = null;
    }

    async function onOperationGroupFile(event, index) {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      const group = operationGroups.value[index];
      group.dataset_name = file.name || "";
      group.group_name = operationDatasetStem(file.name) || `数据组 ${index + 1}`;
      group.jsonl = "";
      group.count = 0;
      group.importing = true;
      group.import_summary = null;
      group.import_warnings = [];
      group.import_errors = [];
      groupAlignment.value = null;
      errors.value = [];
      try {
        const parsed = await parseOperationDatasetFile(file);
        group.jsonl = parsed.jsonl || "";
        group.count = parsed.count || 0;
        group.import_summary = parsed.summary || null;
        group.import_warnings = parsed.warnings || [];
        group.import_errors = parsed.errors || [];
        if (!group.count) {
          errors.value = group.import_errors.length
            ? group.import_errors.map((error) => `${group.group_name}：${error}`)
            : [`${group.group_name}：数据集中没有可导入的数据`];
        }
      } catch (error) {
        group.import_errors = [error?.message || String(error)];
        errors.value = [`${group.group_name}：${group.import_errors[0]}`];
      } finally {
        group.importing = false;
      }
    }

    async function alignOperationGroups() {
      const groups = operationGroups.value.filter((group) => group.jsonl.trim());
      if (groups.length < 2) {
        errors.value = ["请至少为两个实验组选择可用的数据集"];
        return false;
      }
      groupAligning.value = true;
      errors.value = [];
      try {
        const response = await fetch("/api/operation/groups/align", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ groups }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(providerApiErrorText(data, "多组预校验失败"));
        groupAlignment.value = data;
        items.value = data.cases || [];
        errors.value = [...(data.errors || [])];
        datasetName.value = groups.map((group) => group.dataset_name).filter(Boolean).join(" + ");
        return items.value.length > 0;
      } catch (error) {
        groupAlignment.value = null;
        items.value = [];
        errors.value = [error?.message || String(error)];
        return false;
      } finally {
        groupAligning.value = false;
      }
    }

    const canSubmit = computed(() => {
      const isAppendSubmit = mode.value === "operation" && submitMode.value === "append";
      if (appendPreviewing.value) return false;
      if (executionMode.value !== "extract_only" && !isAppendSubmit && selectedProviderId.value && !selectedProviderModel.value.trim()) return false;
      if (
        mode.value === "operation"
        && submitMode.value === "append"
        && !selectedAppendTarget.value
      ) return false;
      if (isMultiGroupMode.value) {
        return !groupAligning.value
          && !operationGroups.value.some((group) => group.importing)
          && operationGroups.value.filter((group) => group.jsonl.trim()).length >= 2;
      }
      if (isVideoMode.value)
        return !opPreparing.value && opItems.value.some(
          (it, index) => (it.inputError || (it.query.trim()
            && ((it.frames || []).length || it.videoPath)))
            && (
              !hasImportedOperationDataset.value
              || importedDatasetSelections.value[String(index)] !== false
            ),
        );
      if (mode.value === "fact_check") {
        if (factInputLoading.value) return false;
        if (factInputSource.value === "file") return items.value.length > 0;
        return factInputSource.value === "paste" && !!text.value.trim()
          && (factParsedPaste.value !== text.value || items.value.length > 0);
      }
      return !!text.value;
    });

    async function doParse() {
      const body = { mode: mode.value };
      if (isJsonl.value && fileText.value) body.jsonl = fileText.value;
      else body.text = text.value;
      const r = await fetch("/api/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await r.json();
      items.value = d.items;
      errors.value = d.errors;
      previewPage.value = 1;
      if (errors.value.length) console.log("解析错误：", errors.value);
    }

    async function submit(appendConfirmed = false, automaticPreview = false) {
      runError.value = "";
      const requestRateLimit = requestRateLimitPayload();
      const requestRateLimitError = batchValidationError() || requestRateLimitValidationError(requestRateLimit);
      if (requestRateLimitError) {
        runError.value = requestRateLimitError;
        return;
      }
      const isAppendSubmit = mode.value === "operation" && submitMode.value === "append";
      const isConfirmedAppend = isAppendSubmit && appendConfirmed === true;
      const isAutomaticPreview = isAppendSubmit && automaticPreview === true;
      if (isMultiGroupMode.value) {
        if (!(await alignOperationGroups())) return;
        items.value = groupAlignment.value?.cases || [];
        if (!items.value.length) {
          alert("预校验后没有可评估的 case，请检查 case_id 和数据格式。");
          return;
        }
      } else if (isVideoMode.value) {
        const valid = opItems.value.map((it, sourceIndex) => ({ it, sourceIndex })).filter(
          ({ it, sourceIndex }) => (it.inputError || (it.query.trim()
            && ((it.frames || []).length || it.videoPath)))
            && (
              !hasImportedOperationDataset.value
              || importedDatasetSelections.value[String(sourceIndex)] !== false
            ),
        );
        if (valid.some(({it}) => it.answerUploading)) {
          runError.value = "请等待回答长图上传完成";
          return;
        }
        if (!valid.length) {
          if (hasImportedOperationDataset.value && selectedImportedDatasetCount.value === 0) {
            runError.value = "没有需要评估的数据，请至少勾选一条导入数据。";
            return;
          }
          alert("请为每题填写 query，并提供视频路径或上传视频后再评估。");
          return;
        }
        items.value = valid.map(({ it, sourceIndex }) => {
          const item = {
            id: it.id || `${mode.value === "operation" ? "op" : "rich"}${sourceIndex + 1}`,
            query: it.query.trim(),
            context: (it.context || "").trim(),
            video_path: it.videoPath,
          };
          if (mode.value === "operation") {
            item.category = "operation";
            if (it.user_profile_snapshot) item.user_profile_snapshot = it.user_profile_snapshot;
            if (it.user_profile_snapshot_attachments?.trim()) item.user_profile_snapshot_attachments = it.user_profile_snapshot_attachments.trim();
            for (const key of ["picture_path", "picture_obs_url"]) {
              if (it[key]?.trim()) item[key] = it[key].trim();
            }
            if (typeof it.expected_result === "string") item.expected_result = it.expected_result.trim();
            item.answer = (it.answer || "").trim();
            if (it.inputError) item.input_error = it.inputError;
            if ((it.inputWarnings || []).length) item.input_warnings = [...it.inputWarnings];
            if ((it.queryImages || []).length) item.query_images = [...it.queryImages];
            if (it.sessionGroup || Object.prototype.hasOwnProperty.call(it.sourceData || {}, "session_group")) {
              item.session_group = it.sessionGroup;
            }
            item.attachment_url_domain = it.attachmentUrlDomain || "";
            item.attachment_url_ip = it.attachmentUrlIp || "";
            if ((it.turns || []).length || it.evaluationScope === "latest_turn") {
              if ((it.turns || []).length) item.turns = it.turns;
              item.case_id = it.caseId ?? item.id;
              if (it.conversationId) item.conversation_id = it.conversationId;
              if (it.evaluationScope) item.evaluation_scope = it.evaluationScope;
              if (it.turnIndex != null) item.turn_index = it.turnIndex;
              if (it.turnCount != null) item.turn_count = it.turnCount;
            }
          } else {
            // rich_content / rich_content_quality
            item.category = (it.category || "").trim() || "default";
            item.answer_text = (it.answer || "").trim();
          }
          if ((it.frames || []).length) {
            item.media = [it.videoPath];
            item.frames = it.frames;
          }
          if (Number.isFinite(it.taskStartTime)) item.task_start_time = it.taskStartTime;
          if (Number.isFinite(it.taskEndTime)) item.task_end_time = it.taskEndTime;
          if (Number.isFinite(it.contentStartTime)) item.content_start_time = it.contentStartTime;
          if (Number.isFinite(it.contentEndTime)) item.content_end_time = it.contentEndTime;
          if (Number.isFinite(it.sourceLine)) item.source_line = it.sourceLine;
          if (it.sourceData) item.source_data = it.sourceData;
          return item;
        });
        errors.value = [];
      } else if (mode.value === "fact_check") {
        if (!canSubmit.value) return;
        if (factInputSource.value === "paste" && factParsedPaste.value !== text.value && !(await parseFactPaste())) return;
      } else {
        // 自动解析最新输入（用户可跳过手动"解析预览"）
        await doParse();
        if (!items.value.length) {
          alert("解析后没有可评估的题。请检查格式：每行『问题 ||| 回答』。");
          return;
        }
      }
      const submittedItems = isConfirmedAppend
        ? items.value.filter((item, index) => {
            const newRow = (appendMergePreview.value?.new_items || []).find(
              (row) => Number(row.incoming_position) === index,
            );
            return !newRow || appendNewSelections.value[String(index)] !== false;
          })
        : items.value;
      if (isConfirmedAppend && !submittedItems.length) {
        runError.value = "没有需要追加的数据，请至少勾选一条新增数据。";
        return;
      }
      results.value = [];
      summary.value = null;
      progressEvents.value = {};
      barChartRefs.value = [];
      activeSkill.value = "";
      resultQuery.value = "";
      correctnessFilter.value = "";
      problemDimFilter.value = "";
      resultPage.value = 1;
      progress.value = 0;
      total.value = isAppendSubmit
        ? Number(selectedAppendTarget.value?.total || 0)
          + (isConfirmedAppend ? selectedAppendNewCount.value : items.value.length)
        : submittedItems.length;
      itemProgress.value = isAppendSubmit ? {} : Object.fromEntries(
        submittedItems.map((item, index) => [
          index,
          {
            item_index: index,
            item_id: item.id || `q${index}`,
            status: "pending",
            percent: 0,
            message: "排队中",
            stage_rank: 0,
          },
        ])
      );
      running.value = !isAutomaticPreview;
      appendPreviewing.value = isAutomaticPreview;
      runKind.value = isAppendSubmit ? "append" : "initial";
      rerunProgressIndices.value = [];
      progressView.value = "all";
      const body = {
        mode: isMultiGroupMode.value ? "operation" : mode.value,
        items: submittedItems,
        dataset_name: datasetName.value || (isVideoMode.value ? "手动录入" : (isJsonl.value ? "未命名数据集.jsonl" : "文本输入")),
        submit_mode: isAppendSubmit ? "append" : "create",
        task_id: isAppendSubmit ? appendTargetTaskId.value : "",
        conflict_policy: isAppendSubmit
          ? (isConfirmedAppend ? "resolve" : "preview")
          : "reject",
        conflict_resolutions: isConfirmedAppend
          ? appendConflictResolutions.value
          : {},
        options: {
          judges: ["operation", "operation_multi_group"].includes(mode.value)
            ? defaultJudgeSelection("operation")
            : selectedJudges.value,
          visual_judge: visualJudge.value,
          model: selectedModel.value,
          ...(selectedProviderId.value ? {
            judge_backend: {
              provider_id: selectedProviderId.value,
              model: selectedProviderModel.value,
            },
          } : {}),
          ...(hasSearchSettings.value && selectedSearchProviderId.value ? {
            search_provider_id: selectedSearchProviderId.value,
          } : {}),
          concurrency: concurrency.value,
          ...(["operation", "operation_multi_group"].includes(mode.value) ? { execution_mode: executionMode.value } : {}),
          ...(!isAppendSubmit && ["operation", "operation_multi_group"].includes(mode.value)
            ? operationVersionOptions(executionMode.value, selectedKeyframeVersion.value, selectedStandardVersion.value) : {}),
          request_rate_limit: requestRateLimit,
          eval_timeout_s: evalTimeout.value,
          ...(isMultiGroupMode.value ? {
            operation_layout: "multi_group",
            operation_groups: groupAlignment.value?.groups || [],
            alignment_summary: groupAlignment.value?.summary || {},
          } : {}),
        },
      };
      let r;
      try {
        r = await fetch("/api/eval", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      } catch (error) {
        running.value = false;
        appendPreviewing.value = false;
        itemProgress.value = {};
        runError.value = "无法启动评估：" + (error?.message || "网络错误");
        return;
      }
      const d = await r.json().catch(() => ({}));
      if (!r.ok || !d.task_id) {
        running.value = false;
        appendPreviewing.value = false;
        itemProgress.value = {};
        const detail = typeof d.detail === "string" ? d.detail : "服务端拒绝了评估请求";
        runError.value = "无法启动评估：" + detail;
        return;
      }
      if (isAppendSubmit && d.action === "preview") {
        running.value = false;
        appendPreviewing.value = false;
        itemProgress.value = {};
        appendMergePreview.value = d.merge_preview || {
          conflicts: [],
          new_items: [],
          incoming_total: items.value.length,
          new_count: items.value.length,
          conflict_count: 0,
        };
        appendPreviewTab.value = (appendMergePreview.value.new_items || []).length
          ? "new"
          : "conflicts";
        appendNewSelections.value = Object.fromEntries(
          (appendMergePreview.value.new_items || []).map(
            (row) => [String(row.incoming_position), true],
          ),
        );
        appendNewPreviewPage.value = 1;
        appendConflictResolutions.value = Object.fromEntries(
          (appendMergePreview.value.conflicts || [])
            .filter((conflict) => conflict.recommended_action)
            .map((conflict) => [String(conflict.key), conflict.recommended_action]),
        );
        return;
      }
      appendPreviewing.value = false;
      taskId.value = d.task_id;
      loadedTaskOptions.value = { ...body.options, ...d.operation_versions, version_info: d.version_info };
      forkKeyframeVersion.value = loadedTaskOptions.value.keyframe_version || "";
      forkStandardVersion.value = loadedTaskOptions.value.standard_version || "";
      eventCursor.value = 0;
      if (isAppendSubmit) {
        clearAppendConflictPreview();
        await loadHistoryTask(d.task_id, false);
        await loadHistory();
        return;
      }
      loadHistory();
      connectSSE();
    }

    async function reconcileTaskAfterError(message) {
      let snapshot = null;
      try {
        const response = await fetch(`/api/history/${taskId.value}`);
        if (response.ok) snapshot = await response.json();
      } catch (_) {}
      const snapshotResults = snapshot?.results || results.value;
      const resultByIndex = new Map(snapshotResults.map((entry) => [entry.index, entry]));
      const snapshotProgress = snapshot?.item_progress || {};
      progressEvents.value = snapshot?.progress_events
        ? normalizeProgressEvents(snapshot.progress_events)
        : progressEvents.value;
      const reconciled = {};
      items.value.forEach((item, index) => {
        const previous = itemProgress.value[index] || {};
        const remote = snapshotProgress[index] || snapshotProgress[String(index)] || {};
        const result = resultByIndex.get(index);
        let status = remote.status || previous.status || "error";
        let rowMessage = remote.message || previous.message || "";
        if (result) {
          status = result.error ? "error" : "done";
          rowMessage = result.error ? "评测失败" : "评测完成";
        } else if (status !== "done" && status !== "error") {
          status = "error";
          rowMessage = `任务中断：${message}`;
        }
        const updatedAt = Date.parse(remote.updated_at || "");
        reconciled[index] = {
          ...previous,
          ...remote,
          status,
          message: rowMessage,
          percent: status === "done" || status === "error" ? 100 : (remote.percent ?? previous.percent ?? 0),
          stage_rank: status === "done" ? 4 : (remote.stage_rank ?? previous.stage_rank ?? 0),
          finished_at: previous.finished_at
            || (Number.isFinite(updatedAt) ? updatedAt : Date.now()),
        };
      });
      results.value = snapshotResults;
      progress.value = Number.isFinite(Number(snapshot?.done_total))
        ? Number(snapshot.done_total)
        : snapshotResults.filter((result) => !result?.error).length;
      itemProgress.value = reconciled;
      if (snapshot?.summary) summary.value = snapshot.summary;
    }

    function connectSSE() {
      disconnectSSE();
      const connectedTaskId = taskId.value;
      if (!connectedTaskId) return;
      const after = Math.max(0, Number(eventCursor.value) || 0);
      const es = new EventSource(
        `/api/eval/${connectedTaskId}/stream?after=${encodeURIComponent(after)}`,
      );
      activeEventSource = es;
      const rememberCursor = (event) => {
        const cursor = Number(event.lastEventId);
        if (Number.isFinite(cursor) && cursor > eventCursor.value) {
          eventCursor.value = cursor;
        }
      };
      es.addEventListener("task_state", (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        const d = JSON.parse(e.data);
        total.value = Number.isFinite(Number(d.total)) ? Number(d.total) : total.value;
        progress.value = Number.isFinite(Number(d.progress)) ? Number(d.progress) : progress.value;
        running.value = isActiveHistoryStatus(d.status);
        runKind.value = d.run_kind === "rerun" || d.status === "rerunning"
          ? "rerun"
          : d.run_kind === "append" || d.active_append
            ? "append"
            : "initial";
        if (runKind.value === "rerun") {
          rerunProgress.value = Number(d.rerun_progress || d.active_rerun?.done || 0);
          rerunTotal.value = Number(d.rerun_total || d.active_rerun?.total || 0);
          const indices = d.active_rerun?.item_indices || [];
          if (indices.length) {
            rerunProgressIndices.value = [...indices];
            setProgressView("rerun");
          }
        }
      });
      es.addEventListener("rerun_start", (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        const d = JSON.parse(e.data);
        runKind.value = "rerun";
        rerunProgress.value = Number(d.done || 0);
        rerunTotal.value = Number(d.total || 0);
        rerunProgressIndices.value = [...(d.item_indices || [])];
        setProgressView("rerun");
        running.value = true;
      });
      es.addEventListener("item_progress", (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        const d = JSON.parse(e.data);
        mergeItemProgress(d);
      });
      es.addEventListener("progress_event", (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        appendProgressEvent(JSON.parse(e.data));
      });
      es.addEventListener("result", (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        const d = JSON.parse(e.data);
        const existing = results.value.findIndex((entry) => entry.index === d.result.index);
        if (existing >= 0) {
          results.value = results.value.map((entry, index) => index === existing ? d.result : entry);
        } else {
          results.value = [...results.value, d.result];
        }
        progress.value = d.progress;
        if (d.rerun) {
          runKind.value = "rerun";
          rerunProgress.value = Number(d.rerun_progress || 0);
          rerunTotal.value = Number(d.rerun_total || rerunTotal.value || 0);
        } else if (d.append) {
          runKind.value = "append";
        }
        const index = d.result.index;
        if (index != null) {
          const previous = itemProgress.value[index] || {};
          itemProgress.value = {
            ...itemProgress.value,
            [index]: {
              ...previous,
              status: d.result.error ? "error" : "done",
              percent: 100,
              message: d.result.error ? "评测失败" : "评测完成",
              stage_rank: d.result.error ? (previous.stage_rank ?? 0) : 4,
              finished_at: Date.now(),
            },
          };
        }
      });
      es.addEventListener("done", async (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        running.value = false;
        es.close();
        if (activeEventSource === es) activeEventSource = null;
        await loadHistoryTask(connectedTaskId, false);
        await loadHistory();
      });
      es.addEventListener("error", async (e) => {
        if (taskId.value !== connectedTaskId) return;
        // 原生 EventSource 网络错误没有 data，让浏览器按协议自动重连并回放状态。
        if (!e.data) return;
        rememberCursor(e);
        let message = "未知错误";
        try {
          const d = JSON.parse(e.data);
          message = d.message || message;
        } catch (_) {}
        running.value = false;
        es.close();
        if (activeEventSource === es) activeEventSource = null;
        await reconcileTaskAfterError(message);
        runError.value = "评估出错：" + message;
        await loadHistory();
      });
      es.addEventListener("cancelled", async (e) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(e);
        let message = "任务已中断";
        try {
          message = JSON.parse(e.data).message || message;
        } catch (_) {}
        running.value = false;
        es.close();
        if (activeEventSource === es) activeEventSource = null;
        await loadHistoryTask(connectedTaskId, false);
        runError.value = message;
        await loadHistory();
      });
      const finishRerun = async (event, cancelled = false) => {
        if (taskId.value !== connectedTaskId) return;
        rememberCursor(event);
        running.value = false;
        es.close();
        if (activeEventSource === es) activeEventSource = null;
        await loadHistoryTask(connectedTaskId, false);
        if (cancelled) runError.value = "用户手动中断重跑；已完成的重跑结果已保留";
        await loadHistory();
      };
      es.addEventListener("rerun_done", (event) => finishRerun(event, false));
      es.addEventListener("rerun_cancelled", (event) => finishRerun(event, true));
    }

    function isNA(r, dim) {
      return r.na_dimensions && r.na_dimensions.includes(dim);
    }
    function cellTitle(r, c) {
      if (c.key === "relevance" || c.key === "truthfulness") return r[c.key + "_reason"] || "";
      // 维度列 hover 显示该维度的打分理由（rubric_reasons）；N/A 维度显示"不适用"
      if (c.rubricDim && isNA(r, c.rubricDim)) {
        return "[不适用] " + (r.rubric_reasons && r.rubric_reasons[c.rubricDim]
          ? r.rubric_reasons[c.rubricDim] : "该维度与本题/本答案无关");
      }
      if (c.rubricDim && r.rubric_reasons && r.rubric_reasons[c.rubricDim]) {
        return r.rubric_reasons[c.rubricDim];
      }
      if (c.key === "execution_routes") return r.route_rationale || "";
      return "";
    }
    function operationResultItem(result) {
      const index = Number(result?.index);
      const indexedItem = Number.isInteger(index) ? items.value[index] : null;
      return indexedItem || items.value.find((candidate) =>
        String(candidate?.id || "") === String(result?.item_id || "")
      );
    }
    function operationResultAnswer(result) {
      const direct = result?.answer;
      if (direct != null && String(direct) !== "") return direct;
      const item = operationResultItem(result);
      return item?.answer
        ?? item?.agent_statement
        ?? item?.source_data?.agent_statement
        ?? item?.source_data?.answer
        ?? "";
    }

    function cell(r, c) {
      if (c.personalInput) {
        const value = operationResultItem(r)?.[c.key];
        return value && typeof value === "object" ? JSON.stringify(value, null, 2) : value ?? "";
      }
      if (c.personal) {
        const entry = r.personalization?.[c.personal];
        return c.reason ? entry?.reason || "" : ({5: "ok", 3: "pok", 1: "nok"})[entry?.score] || "";
      }
      if (c.key === "evaluation_status") return ({ not_evaluated: "待评估", done: "已评估", error: "失败" })[r[c.key]] || "—";
      if (c.key === "preparation_status") return r.error ? "失败" : r[c.key] === "ready" ? "已完成" : "—";
      const v = r[c.key];
      if (c.key === "relevance") return factRelevanceLabels[v] || "—";
      if (c.key === "truthfulness") return factTruthfulnessLabels[v] || "—";
      if (c.rubricDim) {
        if (isNA(r, c.rubricDim)) return "N/A";
        return r.rubric && r.rubric[c.rubricDim] != null ? r.rubric[c.rubricDim] : "";
      }
      if (c.key === "category") return r.category_display || (!v || v === "default" ? "通用" : v);
      if (c.key === "answer" && mode.value === "operation") return operationResultAnswer(r);
      if (c.key === "agree") {
        if (v === undefined) return "";
        return v === true ? "✓ 一致" : v === false ? "✗ 不一致" : "?";
      }
      if (c.key === "used_search") return v ? "是" : "否";
      if (c.key === "is_low_level") return v === "yes" ? "是" : "否";
      if (c.key === "latency_s") return v != null ? v + "秒" : "";
      if (c.key === "truncated") return v ? "⚠️是(强制判定)" : "";
      if (c.key === "arbitrated") return v ? `⚖️是(${r.arbitrator_confidence ?? "-"})` : "";
      if (c.key === "bidirectional_consistent") return v ? "是" : "否(位置偏差)";
      if (c.key === "winner") return v === "a" ? "A" : v === "b" ? "B" : "平";
      if (c.key === "correctness") {
        if (mode.value === "operation")
          return ({ ok: "✓ 完成", nok: "✗ 未完成或执行错误", no_support: "? 需复核（不计效果）", others: "? 需复核（历史）" }[v] || v) || "";
        return ({ right: "正确", wrong: "错误", partial: "部分", unclear: "不清" }[v] || v) || "";
      }
      if (c.key === "execution_routes") {
        const names = { fast_system: "快系统", skill: "skill", jarvis: "贾维斯", other: "其他" };
        if (Array.isArray(v) && v.length) return v.map((route) => names[route] || route).join("；");
        if (r.route_status === "uncertain") return "不确定";
        if (r.route_status === "insufficient_evidence") return "无法判断";
        return "";
      }
      if (["issue_types", "need_review_cate", "card_types", "card_contents", "superlink_texts"].includes(c.key)) {
        return Array.isArray(v) ? v.join("；") : (v || "");
      }
      if (c.key === "card_presence" || c.key === "superlink_presence") {
        if (mode.value === "operation" && c.key === "card_presence")
          return ({ ok: "是", nok: "否", present: "是", absent: "否", unclear: "" }[v] ?? v) || "";
        return ({ present: "是", absent: "否", unclear: "不清楚" }[v] || v) || "";
      }
      if (c.key === "card_suitability" || c.key === "superlink_suitability") {
        if (mode.value === "operation" && c.key === "card_suitability")
          return ({ suitable: "ok", unsuitable: "nok", unclear: "", not_applicable: "" }[v] ?? v) || "";
        return ({
          ok: "OK",
          nok: "NOK",
          suitable: "合适",
          partially_suitable: "部分合适",
          unsuitable: "不合适",
          unclear: "不确定",
          not_applicable: "N/A",
        }[v] || v) || "";
      }
      if (c.key === "problem_solved") {
        return ({ ok: "OK", nok: "NOK", need_review: "需复查" }[v] || v) || "";
      }
      if (c.key === "answer_coverage") {
        return ({ complete: "完整", partial: "部分", unclear: "不确定" }[v] || v) || "";
      }
      if (c.key === "superlink_count_type") {
        return ({ exact: "精确", lower_bound: "至少", unknown: "未知" }[v] || v) || "";
      }
      if (c.key === "needs_review") return v ? "T" : "F";
      if (v == null) return "";
      return v;
    }

    function showCellTooltip(event, value) {
      const text = value == null ? "" : String(value);
      if (!text || text.length < 12) return;
      if (tooltipHideTimer) clearTimeout(tooltipHideTimer);
      const rect = event.currentTarget.getBoundingClientRect();
      const width = Math.min(560, Math.max(260, window.innerWidth - 24));
      const left = Math.max(12, Math.min(rect.left, window.innerWidth - width - 12));
      const estimatedHeight = Math.min(360, Math.max(80, Math.ceil(text.length / 30) * 22));
      const below = rect.bottom + 8;
      const top = below + estimatedHeight < window.innerHeight
        ? below
        : Math.max(12, rect.top - estimatedHeight - 8);
      cellTooltip.value = {
        visible: true,
        text,
        style: { left: `${left}px`, top: `${top}px`, width: `${width}px` },
      };
    }

    function scheduleHideCellTooltip() {
      tooltipHideTimer = setTimeout(() => {
        cellTooltip.value.visible = false;
      }, 120);
    }

    function keepCellTooltip() {
      if (tooltipHideTimer) clearTimeout(tooltipHideTimer);
    }

    function hideCellTooltip() {
      cellTooltip.value.visible = false;
    }

    function setBarRef(el, i) {
      if (el) barChartRefs.value[i] = el;
    }

    function renderCharts() {
      nextTick(() => {
        const bs = summary.value && summary.value.by_skill;
        if (!bs || !bs.overview) return;
        // 饼图：垂域样本量分布
        const pieData = bs.overview.filter((s) => s.n_items > 0).map((s) => ({ name: s.display, value: s.n_items }));
        if (pieChart.value && pieData.length) {
          echarts.init(pieChart.value).setOption({
            tooltip: { trigger: "item", formatter: "{b}: {c} 题 ({d}%)" },
            legend: { bottom: 0, type: "scroll" },
            title: { text: "垂域样本分布", left: "center", textStyle: { fontSize: 13 } },
            series: [{ type: "pie", radius: ["30%", "60%"], center: ["50%", "48%"], data: pieData }],
          });
        }
        // 各垂域维度问题分布：两列卡片中的竖向柱状图
        (bs.sections || []).forEach((s, i) => {
          const el = barChartRefs.value[i];
          if (!el || !s.n_items) return;
          const dpd = s.dim_problem_dist || {};
          const dims = Object.keys(dpd).filter((d) => dpd[d].rate > 0);
          if (!dims.length) return;
          const chart = echarts.getInstanceByDom(el) || echarts.init(el);
          chart.setOption({
            tooltip: {
              trigger: "axis",
              formatter: (ctx) => {
                const d = dims[ctx[0].dataIndex];
                const allIds = dpd[d].item_ids || [];
                const shownIds = allIds.slice(0, 5);
                const count = dpd[d].count ?? allIds.length;
                const preview = shownIds.length ? `<br/>示例题号：${shownIds.join(", ")}` : "";
                return `${d}：${(ctx[0].value * 100).toFixed(0)}%<br/>问题题目：${count} 题${preview}<br/><span style="color:#9ca3af">点击柱子查看完整明细</span>`;
              },
            },
            grid: { left: 48, right: 18, top: 42, bottom: 62 },
            title: { text: `${s.display} 维度问题占比（N=${s.n_items}）`, left: "center", textStyle: { fontSize: 12 } },
            xAxis: {
              type: "category",
              data: dims,
              axisLabel: { interval: 0, rotate: dims.length > 3 ? 24 : 0, fontSize: 11 },
            },
            yAxis: { type: "value", max: 1, axisLabel: { formatter: (v) => v * 100 + "%" } },
            series: [
              {
                type: "bar",
                data: dims.map((d) => dpd[d].rate),
                itemStyle: { color: "#e6a23c" },
                emphasis: { itemStyle: { color: "#d97706" } },
                cursor: "pointer",
                label: { show: true, position: "top", formatter: (ctx) => (ctx.value * 100).toFixed(0) + "%" },
              },
            ],
          });
          chart.off("click");
          chart.on("click", (params) => {
            const dimension = dims[params.dataIndex];
            if (dimension) drillDownDimension(s.skill, dimension);
          });
        });
      });
    }

    function formatTime(ts) {
      if (!ts) return "";
      const d = new Date(ts * 1000);
      if (Number.isNaN(d.getTime())) return String(ts);
      return d.toLocaleString();
    }

    function formatHistoryDuration(item) {
      const startedAt = Number(item?.started_at);
      const storedSeconds = item?.duration_s == null
        ? Number.NaN
        : Number(item.duration_s);
      const runningSeconds = item?.active_append && Number.isFinite(storedSeconds)
        ? storedSeconds
        : isActiveHistoryStatus(item?.status) && startedAt > 0
        ? clockNow.value / 1000 - startedAt
        : null;
      const rawSeconds = runningSeconds != null
        ? runningSeconds
        : Number.isFinite(storedSeconds) && storedSeconds >= 0
          ? storedSeconds
          : null;
      if (rawSeconds == null) return "—";
      let seconds = Math.max(0, Math.round(rawSeconds));
      const days = Math.floor(seconds / 86400);
      seconds %= 86400;
      const hours = Math.floor(seconds / 3600);
      seconds %= 3600;
      const minutes = Math.floor(seconds / 60);
      seconds %= 60;
      const parts = [];
      if (days) parts.push(`${days}天`);
      if (hours) parts.push(`${hours}小时`);
      if (minutes) parts.push(`${minutes}分`);
      if (seconds || !parts.length) parts.push(`${seconds}秒`);
      return parts.join("");
    }

    function datasetStatusLabel(status) {
      return status === "excluded" ? "已排除" : "有效";
    }

    function datasetEvaluationStatusLabel(status) {
      return ({ succeeded: "已完成", failed: "评估失败", missing: "待评估" }[status] || status || "—");
    }

    function datasetBatchStatusLabel(status) {
      return status === "rolled_back" ? "已回滚" : "有效";
    }

    function datasetChangeActionLabel(action) {
      return ({
        add: "新增",
        replace: "替换",
        exclude: "排除",
        restore: "恢复",
        rollback_batch: "回滚批次",
      }[action] || action || "—");
    }

    async function loadDatasetMaintenance(showError = true) {
      if (!taskId.value || mode.value !== "operation" || isMultiGroupMode.value) {
        datasetMaintenance.value = null;
        return;
      }
      datasetMaintenanceLoading.value = true;
      datasetMaintenanceError.value = "";
      try {
        const response = await fetch(`/api/eval/${encodeURIComponent(taskId.value)}/dataset`);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        datasetMaintenance.value = data;
        datasetMaintenanceSelected.value = new Set();
        datasetMaintenancePage.value = Math.min(
          datasetMaintenancePage.value,
          Math.max(1, Math.ceil((data.items || []).length / datasetMaintenancePageSize.value)),
        );
      } catch (error) {
        datasetMaintenanceError.value = error?.message || "数据集维护信息加载失败";
        if (showError) alert(`数据集维护信息加载失败：${datasetMaintenanceError.value}`);
      } finally {
        datasetMaintenanceLoading.value = false;
      }
    }

    function isDatasetMaintenanceSelected(item) {
      return datasetMaintenanceSelected.value.has(Number(item.item_index));
    }

    function setDatasetMaintenanceSelected(item, selected) {
      const next = new Set(datasetMaintenanceSelected.value);
      const index = Number(item.item_index);
      if (selected) next.add(index);
      else next.delete(index);
      datasetMaintenanceSelected.value = next;
    }

    function togglePagedDatasetMaintenanceSelection(selected) {
      const next = new Set(datasetMaintenanceSelected.value);
      pagedDatasetMaintenanceItems.value.forEach((item) => {
        const index = Number(item.item_index);
        if (selected) next.add(index);
        else next.delete(index);
      });
      datasetMaintenanceSelected.value = next;
    }

    function clearDatasetMaintenanceSelection() {
      datasetMaintenanceSelected.value = new Set();
    }

    async function changeDatasetItemStatus(action) {
      const expectedStatus = action === "exclude" ? "active" : "excluded";
      const indices = selectedDatasetMaintenanceItems.value
        .filter((item) => (
          expectedStatus === "active"
            ? item.dataset_status !== "excluded"
            : item.dataset_status === "excluded"
        ))
        .map((item) => Number(item.item_index));
      if (!indices.length) return;
      const actionLabel = action === "exclude" ? "排除" : "恢复";
      if (!confirm(`确认${actionLabel}选中的 ${indices.length} 条数据？`)) return;
      const reason = prompt(`${actionLabel}原因（可选）`, "") || "";
      datasetMaintenanceLoading.value = true;
      try {
        const response = await fetch(
          `/api/eval/${encodeURIComponent(taskId.value)}/dataset/items/${action}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ item_indices: indices, reason }),
          },
        );
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        datasetMaintenance.value = data;
        datasetMaintenanceSelected.value = new Set();
        await loadHistoryTask(taskId.value, false);
        await loadHistory();
      } catch (error) {
        alert(`${actionLabel}失败：${error?.message || "未知错误"}`);
      } finally {
        datasetMaintenanceLoading.value = false;
      }
    }

    async function rollbackDatasetBatch(batch) {
      if (!batch?.rollback_allowed) return;
      if (!confirm(`确认回滚追加批次「${batch.source_dataset_name || batch.batch_id}」？新增题目将被排除，覆盖题目将恢复旧版本。`)) return;
      const reason = prompt("回滚原因（可选）", "") || "";
      datasetMaintenanceLoading.value = true;
      try {
        const response = await fetch(
          `/api/eval/${encodeURIComponent(taskId.value)}/dataset/batches/${encodeURIComponent(batch.batch_id)}/rollback`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reason }),
          },
        );
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        datasetMaintenance.value = data;
        datasetMaintenanceSelected.value = new Set();
        await loadHistoryTask(taskId.value, false);
        await loadHistory();
      } catch (error) {
        alert(`批次回滚失败：${error?.message || "未知错误"}`);
      } finally {
        datasetMaintenanceLoading.value = false;
      }
    }

    function datasetBatchExportUrl(batch) {
      if (!taskId.value || !batch?.batch_id || !batch.downloadable) return "";
      return `/api/eval/${encodeURIComponent(taskId.value)}/dataset/batches/${encodeURIComponent(batch.batch_id)}/export`;
    }

    function changeDatasetMaintenancePage(offset) {
      datasetMaintenancePage.value = Math.min(
        datasetMaintenancePageCount.value,
        Math.max(1, datasetMaintenancePage.value + offset),
      );
    }

    async function loadHistory() {
      const request = ++historyListRequest;
      loadingHistory.value = true;
      historyLoadError.value = "";
      try {
        const params = new URLSearchParams({
          page: String(historyPage.value),
          page_size: String(historyPageSize.value),
        });
        if (factHistoryScope.value) params.set("mode", "fact_check");
        const r = await fetch(`/api/history?${params}`);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const d = await r.json();
        if (request !== historyListRequest) return;
        historyItems.value = d.items || [];
        historyTotal.value = Number.isFinite(Number(d.total))
          ? Number(d.total)
          : historyItems.value.length;
        if (historyPage.value > historyPageCount.value) {
          historyPage.value = historyPageCount.value;
          return loadHistory();
        }
        historyJumpPage.value = "";
        historyNoteDrafts.value = Object.fromEntries(
          historyItems.value.map((item) => [item.task_id, item.note || ""]),
        );
        historyNoteEditing.value = {};
        if (appendTargetTaskId.value) {
          const refreshed = historyItems.value.find(
            (item) => item.task_id === appendTargetTaskId.value,
          );
          if (refreshed) appendTargetMeta.value = { ...refreshed };
        }
      } catch (error) {
        if (request !== historyListRequest) return;
        historyLoadError.value = "历史记录加载失败，请点击刷新重试。";
        console.error("历史记录加载失败", error);
      } finally {
        if (request === historyListRequest) loadingHistory.value = false;
      }
    }

    watch(factHistoryScope, () => {
      historyItems.value = [];
      historyTotal.value = 0;
      historyPage.value = 1;
      historyJumpPage.value = "";
      loadHistory();
    }, { flush: "sync" });

    function editHistoryNote(item) {
      historyNoteDrafts.value[item.task_id] = item.note || "";
      historyNoteEditing.value[item.task_id] = true;
    }

    function cancelHistoryNote(item) {
      historyNoteDrafts.value[item.task_id] = item.note || "";
      historyNoteEditing.value[item.task_id] = false;
    }

    async function saveHistoryNote(item) {
      const note = String(historyNoteDrafts.value[item.task_id] || "").trim();
      const response = await fetch(`/api/history/${item.task_id}/note`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        alert("备注保存失败：" + (data.detail || "未知错误"));
        return;
      }
      item.note = data.note || "";
      historyNoteDrafts.value[item.task_id] = item.note;
      historyNoteEditing.value[item.task_id] = false;
    }

    async function delHistory(id) {
      if (!confirm("确认删除这条历史记录？删除后不可恢复。")) return;
      const r = await fetch(`/api/history/${id}`, { method: "DELETE" });
      if (!r.ok) {
        const data = await r.json().catch(() => ({}));
        alert("删除失败：" + (data.detail || "未知错误"));
        return;
      }
      if (taskId.value === id) {
        taskId.value = "";
        results.value = [];
        summary.value = null;
      }
      if (appendTargetTaskId.value === id) clearAppendTarget();
      if (comparisonSelectedItems.value[id]) {
        const next = { ...comparisonSelectedItems.value };
        delete next[id];
        comparisonSelectedItems.value = next;
        if (comparisonBaselineTaskId.value === id) {
          comparisonBaselineTaskId.value = Object.keys(next)[0] || "";
        }
        historyComparison.value = null;
      }
      if (comparisonSources.value.some((source) => source.source_id === id)) {
        removeComparisonSource(id);
      }
      await loadHistory();
    }

    function canCompareHistoryItem(item) {
      return item?.mode === "operation"
        && item?.execution_mode !== "extract_only"
        && item?.operation_layout !== "multi_group"
        && ["completed", "partial_completed", "done"].includes(item?.status);
    }

    function canAppendHistoryItem(item) {
      return item?.mode === "operation"
        && item?.execution_mode !== "extract_only"
        && item?.operation_layout !== "multi_group"
        && [
          "completed", "partial_completed", "failed", "cancelled",
          "done", "error",
        ].includes(item?.status);
    }

    function hasOperationInputForAppend() {
      return opItems.value.some(
        (item) => item.query.trim() && ((item.frames || []).length || item.videoPath),
      );
    }

    async function selectAppendTarget(item) {
      if (!canAppendHistoryItem(item)) return;
      submitMode.value = "append";
      appendTargetTaskId.value = item.task_id;
      appendTargetMeta.value = { ...item };
      clearAppendConflictPreview();
      nextTick(() => {
        document.querySelector(".append-submit-config")?.scrollIntoView({
          behavior: "smooth",
          block: "center",
        });
      });
      if (hasOperationInputForAppend() && !opPreparing.value) await submit(false, true);
    }

    async function onAppendTargetChange() {
      const selected = appendTargetCandidates.value.find(
        (item) => item.task_id === appendTargetTaskId.value,
      );
      appendTargetMeta.value = selected ? { ...selected } : null;
      clearAppendConflictPreview();
      if (selected && hasOperationInputForAppend() && !opPreparing.value) {
        await submit(false, true);
      }
    }

    async function onSubmitModeChange() {
      clearAppendConflictPreview();
      if (
        submitMode.value === "append"
        && selectedAppendTarget.value
        && hasOperationInputForAppend()
        && !opPreparing.value
      ) {
        await submit(false, true);
      }
    }

    function clearAppendTarget() {
      submitMode.value = "create";
      appendTargetTaskId.value = "";
      appendTargetMeta.value = null;
      clearAppendConflictPreview();
    }

    function clearAppendConflictPreview() {
      appendMergePreview.value = null;
      appendConflictResolutions.value = {};
      appendNewSelections.value = {};
      appendPreviewTab.value = "new";
      appendNewPreviewPage.value = 1;
      appendPreviewing.value = false;
    }

    function setAppendNewPreviewPage(requestedPage) {
      const page = Math.trunc(Number(requestedPage));
      if (!Number.isFinite(page)) return;
      appendNewPreviewPage.value = Math.min(
        appendNewPreviewPageCount.value,
        Math.max(1, page),
      );
    }

    function setAllAppendNewSelections(selected) {
      appendNewSelections.value = Object.fromEntries(
        (appendMergePreview.value?.new_items || []).map(
          (row) => [String(row.incoming_position), Boolean(selected)],
        ),
      );
    }

    function formatAppendPreviewImages(paths) {
      return Array.isArray(paths) && paths.length ? paths.join("；") : "未提供";
    }

    function formatAppendPreviewTimeRange(row) {
      if (row?.turn_windows?.length) {
        return row.turn_windows.map(([start, end], index) => `第${index + 1}轮：${start}–${end} 秒`).join("；");
      }
      const start = row?.task_start_time;
      const end = row?.task_end_time;
      const hasStart = start !== null && start !== undefined && String(start).trim() !== "";
      const hasEnd = end !== null && end !== undefined && String(end).trim() !== "";
      if (!hasStart && !hasEnd) return "使用默认起止时间";
      return `${hasStart ? start : "默认"} 秒 → ${hasEnd ? end : "默认"} 秒`;
    }

    function setAllAppendConflictResolutions(action) {
      appendConflictResolutions.value = Object.fromEntries(
        (appendMergePreview.value?.conflicts || []).map(
          (conflict) => [String(conflict.key), action],
        ),
      );
    }

    function appendEvaluationStatusLabel(status) {
      return {
        succeeded: "已正常产出评测结果",
        failed: "评测调用失败",
        missing: "没有评测结果",
      }[status] || status || "未知";
    }

    async function confirmAppendMerge() {
      if (unresolvedAppendConflictCount.value) return;
      await submit(true);
    }

    function isHistoryComparisonSelected(taskId) {
      return Boolean(comparisonSelectedItems.value[taskId]);
    }

    function toggleHistoryComparisonItem(item, checked) {
      const next = { ...comparisonSelectedItems.value };
      if (checked) {
        if (!canCompareHistoryItem(item)) return;
        if (!next[item.task_id] && Object.keys(next).length >= 5) {
          alert("第一版最多选择 5 个历史批次进行对比");
          return;
        }
        next[item.task_id] = {
          task_id: item.task_id,
          dataset_name: item.dataset_name || item.task_id,
          created_at: item.created_at,
          total: item.total,
          done: item.done,
        };
      } else {
        delete next[item.task_id];
      }
      comparisonSelectedItems.value = next;
      const selectedIds = Object.keys(next);
      if (!selectedIds.includes(comparisonBaselineTaskId.value)) {
        comparisonBaselineTaskId.value = selectedIds[0] || "";
      }
    }

    function clearHistoryComparisonSelection() {
      comparisonSelectedItems.value = {};
      comparisonBaselineTaskId.value = "";
    }

    function addSelectedHistoryComparisonSources() {
      const existing = new Set(comparisonSources.value.map((source) => source.source_id));
      const additions = comparisonSelectedList.value.filter((item) => !existing.has(item.task_id));
      const available = Math.max(0, 5 - comparisonSources.value.length);
      if (additions.length > available) {
        alert(`第一版最多添加 5 个结果集，本次仅添加前 ${available} 个`);
      }
      for (const item of additions.slice(0, available)) {
        comparisonSources.value.push({
          source_id: item.task_id,
          source_type: "history",
          task_id: item.task_id,
          dataset_name: item.dataset_name || item.task_id,
          group_name: item.dataset_name || item.task_id,
          rows: [],
          mapping: { id: "历史快照", index: "历史快照（如有）", query: "历史快照", correctness: "历史结果", issue_types: "历史结果", need_review_cate: "历史结果（如有）", rationale: "历史结果" },
          warnings: [],
          summary: {
            format: "历史任务",
            raw_count: Number(item.total || item.done || 0),
            valid_count: Number(item.done || item.total || 0),
            invalid_count: 0,
            warning_count: 0,
          },
        });
      }
      syncComparisonControl();
      historyComparison.value = null;
      historyComparisonError.value = "";
    }

    async function openComparisonPage() {
      workspacePage.value = "comparison";
      if (!historyItems.value.length) await loadHistory();
      await loadComparisonUploads();
    }

    async function comparisonUploadRequest(url, options = {}) {
      const response = await fetch(url, options);
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || `HTTP ${response.status}`));
      }
      return data;
    }

    async function loadComparisonUploads(page = comparisonUploadsPage.value) {
      const request = ++comparisonUploadsRequest;
      comparisonUploadsLoading.value = true;
      comparisonUploadsError.value = "";
      try {
        const data = await comparisonUploadRequest(`/api/operation/comparison/uploads?page=${page}&page_size=${comparisonUploadsPageSize.value}`);
        if (request !== comparisonUploadsRequest) return;
        comparisonUploads.value = data.items;
        comparisonUploadsPage.value = data.page;
        comparisonUploadsPageCount.value = data.page_count;
        comparisonUploadsTotal.value = data.total;
      } catch (error) {
        if (request === comparisonUploadsRequest) comparisonUploadsError.value = error.message;
      } finally {
        if (request === comparisonUploadsRequest) comparisonUploadsLoading.value = false;
      }
    }

    function isComparisonUploadAdded(sourceId) {
      return comparisonSources.value.some((source) => source.source_id === sourceId);
    }

    async function addComparisonUpload(item) {
      if (comparisonSources.value.length >= 5 || isComparisonUploadAdded(item.source_id)) return;
      comparisonUploadBusy.value = item.source_id;
      comparisonUploadsError.value = "";
      try {
        const source = await comparisonUploadRequest(`/api/operation/comparison/uploads/${item.source_id}`);
        if (comparisonSources.value.length >= 5 || isComparisonUploadAdded(item.source_id)) return;
        comparisonSources.value.push(source);
        syncComparisonControl();
        historyComparison.value = null;
      } catch (error) {
        comparisonUploadsError.value = error.message;
      } finally {
        comparisonUploadBusy.value = "";
      }
    }

    function editComparisonUpload(item) {
      item._nameDraft = item.group_name;
      item._noteDraft = item.note || "";
      item._editing = true;
    }

    async function updateComparisonUpload(sourceId, changes) {
      const saved = await comparisonUploadRequest(`/api/operation/comparison/uploads/${sourceId}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(changes),
      });
      const selected = comparisonSources.value.find((source) => source.source_id === sourceId);
      if (selected) Object.assign(selected, saved);
      const item = comparisonUploads.value.find((source) => source.source_id === sourceId);
      if (item) Object.assign(item, saved, { _editing: false });
      historyComparison.value = null;
      return saved;
    }

    async function saveComparisonUpload(item) {
      comparisonUploadBusy.value = item.source_id;
      comparisonUploadsError.value = "";
      try {
        await updateComparisonUpload(item.source_id, { group_name: item._nameDraft, note: item._noteDraft });
      } catch (error) {
        comparisonUploadsError.value = error.message;
      } finally {
        comparisonUploadBusy.value = "";
      }
    }

    async function deleteComparisonUpload(item) {
      if (!confirm(`确认删除上传结果集「${item.group_name}」？仅删除上传存档，不影响原生批跑历史；当前对比中的该结果集也会移除。`)) return;
      comparisonUploadBusy.value = item.source_id;
      comparisonUploadsError.value = "";
      try {
        await comparisonUploadRequest(`/api/operation/comparison/uploads/${item.source_id}`, { method: "DELETE" });
        if (isComparisonUploadAdded(item.source_id)) removeComparisonSource(item.source_id);
        await loadComparisonUploads();
      } catch (error) {
        comparisonUploadsError.value = error.message;
      } finally {
        comparisonUploadBusy.value = "";
      }
    }

    async function openComparisonFromHistory() {
      addSelectedHistoryComparisonSources();
      await openComparisonPage();
    }

    async function onComparisonResultFile(event) {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file || comparisonSources.value.length >= 5) return;
      comparisonImporting.value = true;
      comparisonImportError.value = "";
      try {
        const body = new FormData();
        body.append("file", file);
        const response = await fetch("/api/operation/comparison/import?compact=true", {
          method: "POST",
          body,
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        if (comparisonSources.value.length < 5) {
          comparisonSources.value.push(data);
        } else {
          comparisonImportError.value = "上传已保存到历史，当前已满 5 组，请移除一组后再添加。";
        }
        syncComparisonControl();
        historyComparison.value = null;
        await loadComparisonUploads(1);
      } catch (error) {
        comparisonImportError.value = error?.message || "评估结果集导入失败";
      } finally {
        comparisonImporting.value = false;
      }
    }

    function removeComparisonSource(sourceId) {
      comparisonSources.value = comparisonSources.value.filter(
        (source) => source.source_id !== sourceId,
      );
      syncComparisonControl();
      historyComparison.value = null;
      historyComparisonError.value = "";
    }

    function syncComparisonControl() {
      comparisonControlSourceId.value = comparisonSources.value[0]?.source_id || "";
    }

    function moveComparisonSource(index, delta) {
      const target = index + delta;
      if (target < 0 || target >= comparisonSources.value.length) return;
      const reordered = [...comparisonSources.value];
      [reordered[index], reordered[target]] = [reordered[target], reordered[index]];
      comparisonSources.value = reordered;
      syncComparisonControl();
      historyComparison.value = null;
      historyComparisonError.value = "";
    }

    function beginComparisonSourceNameEdit(source) {
      source._comparisonNameDraft = source.group_name || source.dataset_name || source.source_id;
      source._editingName = true;
    }

    async function saveComparisonSourceName(source) {
      const name = String(source._comparisonNameDraft || "").trim()
        || source.dataset_name
        || source.source_id;
      if (source.stored) {
        comparisonUploadBusy.value = source.source_id;
        comparisonImportError.value = "";
        try {
          await updateComparisonUpload(source.source_id, { group_name: name });
        } catch (error) {
          comparisonImportError.value = error.message;
          return;
        } finally {
          comparisonUploadBusy.value = "";
        }
      }
      source.group_name = name;
      source._editingName = false;
      historyComparison.value = null;
      historyComparisonError.value = "";
    }

    function cancelComparisonSourceNameEdit(source) {
      source._comparisonNameDraft = source.group_name || source.dataset_name || source.source_id;
      source._editingName = false;
    }

    function clearComparisonSources() {
      comparisonSources.value = [];
      comparisonControlSourceId.value = "";
      historyComparison.value = null;
      historyComparisonError.value = "";
      comparisonImportError.value = "";
    }

    function comparisonSourceRoleLabel(source) {
      const index = Math.max(0, comparisonSources.value.findIndex(
        (item) => item.source_id === source?.source_id,
      ));
      return index === 0 ? "对照组" : `实验组${String.fromCharCode(64 + index)}`;
    }

    function historyComparisonRequestBody() {
      return {
        scope: "common_decidable",
        sources: comparisonSources.value.map((source) => ({
          source_id: source.source_id,
          source_type: source.source_type,
          task_id: source.task_id || "",
          dataset_name: source.dataset_name || "",
          group_name: source.group_name || "",
          stored: !!source.stored,
          rows: source.source_type === "upload" && !source.stored ? (source.rows || []) : [],
        })),
        control_source_id: comparisonSources.value[0]?.source_id || "",
      };
    }

    async function generateHistoryComparison() {
      if (!comparisonCanGenerate.value) return;
      historyComparisonLoading.value = true;
      historyComparisonError.value = "";
      try {
        const response = await fetch("/api/operation/comparison/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(historyComparisonRequestBody()),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        for (const pair of data.pairwise || []) {
          pair._issue_query = "";
          pair._issue_changed_only = false;
          pair._issue_worsened_only = false;
          pair._issue_sort_by = "count_delta";
          pair._issue_sort_direction = "asc";
        }
        historyComparison.value = data;
      } catch (error) {
        historyComparison.value = null;
        historyComparisonError.value = error?.message || "生成对比失败";
      } finally {
        historyComparisonLoading.value = false;
      }
    }

    async function exportHistoryComparison(format = "xlsx") {
      if (format !== "html") format = "xlsx";
      if (!historyComparison.value) return;
      historyComparisonLoading.value = true;
      historyComparisonError.value = "";
      try {
        const response = await fetch(`/api/operation/comparison/export?format=${format}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...historyComparisonRequestBody(), scope: historyComparison.value.scope || "all_valid" }),
        });
        if (!response.ok) {
          const data = await response.json().catch(() => ({}));
          throw new Error(data.detail || `HTTP ${response.status}`);
        }
        const blob = await response.blob();
        const disposition = response.headers.get("Content-Disposition") || "";
        const utf8Match = disposition.match(/filename\*=UTF-8''([^;]+)/i);
        const filename = utf8Match
          ? decodeURIComponent(utf8Match[1])
          : `operation_comparison.${format}`;
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
      } catch (error) {
        historyComparisonError.value = error?.message || "导出对比报告失败";
      } finally {
        historyComparisonLoading.value = false;
      }
    }

    function comparisonCorrectnessCount(group, correctness) {
      const row = (group?.statistics?.correctness_rows || []).find(
        (item) => item.correctness === correctness,
      );
      return row?.count || 0;
    }

    function changeComparisonScope(scope) {
      const current = historyComparison.value;
      const view = current?.comparison_views?.[scope];
      if (!view) return;
      for (const pair of view.pairwise || []) {
        pair._issue_sort_by ||= "count_delta";
        pair._issue_sort_direction ||= "asc";
      }
      historyComparison.value = { ...current, ...view };
    }

    function comparisonIsBestOkRate(group) {
      const current = group?.statistics?.ok_rate;
      if (current == null) return false;
      const rates = (historyComparison.value?.groups || [])
        .map((item) => item?.statistics?.ok_rate)
        .filter((value) => value != null)
        .map(Number);
      if (!rates.length) return false;
      return Math.abs(Number(current) - Math.max(...rates)) < 1e-12;
    }

    function comparisonPairChangeState(pair) {
      if (["improved", "worsened", "close", "unavailable"].includes(pair?.ok_rate_change)) {
        return pair.ok_rate_change;
      }
      if (pair?.ok_rate_delta == null) return "unavailable";
      const threshold = Number(historyComparison.value?.ok_rate_close_threshold ?? 0.01);
      const delta = Number(pair.ok_rate_delta);
      if (delta > threshold) return "improved";
      if (delta < -threshold) return "worsened";
      return "close";
    }

    function comparisonPairChangeClass(pair) {
      const state = comparisonPairChangeState(pair);
      if (state === "improved") return "comparison-delta-improved";
      if (state === "worsened") return "comparison-delta-worsened";
      return "comparison-delta-neutral";
    }

    function comparisonPairChangeLabel(pair) {
      if (pair?.ok_rate_change_label) return pair.ok_rate_change_label;
      return {
        improved: "优化",
        worsened: "劣化",
        close: "接近",
        unavailable: "无有效数据",
      }[comparisonPairChangeState(pair)];
    }

    function comparisonIssueRows(pair) {
      const keyword = String(pair?._issue_query || "").trim().toLocaleLowerCase();
      let rows = [...(pair?.issue_type_rows || [])];
      if (keyword) {
        rows = rows.filter((row) => String(row.issue_type || "").toLocaleLowerCase().includes(keyword));
      }
      if (pair?._issue_changed_only) {
        rows = rows.filter((row) => Number(row.count_delta || 0) !== 0);
      }
      if (pair?._issue_worsened_only) {
        rows = rows.filter((row) => Number(row.count_delta || 0) > 0);
      }
      const sortBy = pair?._issue_sort_by || "count_delta";
      const direction = pair?._issue_sort_direction === "asc" ? 1 : -1;
      const valueOf = (row) => {
        if (sortBy === "abs_count_delta") return Math.abs(Number(row.count_delta || 0));
        if (sortBy === "abs_rate_delta") return Math.abs(Number(row.rate_delta || 0));
        if (sortBy === "issue_type") return String(row.issue_type || "");
        return Number(row?.[sortBy] || 0);
      };
      rows.sort((left, right) => {
        const leftValue = valueOf(left);
        const rightValue = valueOf(right);
        if (typeof leftValue === "string" || typeof rightValue === "string") {
          const compared = String(leftValue).localeCompare(String(rightValue), "zh-CN");
          if (compared) return compared * direction;
        } else if (leftValue !== rightValue) {
          return (leftValue - rightValue) * direction;
        }
        return String(left.issue_type || "").localeCompare(String(right.issue_type || ""), "zh-CN");
      });
      return rows;
    }

    function comparisonIssueDeltaClass(value) {
      const numeric = Number(value || 0);
      if (numeric < 0) return "comparison-delta-improved";
      if (numeric > 0) return "comparison-delta-worsened";
      return "comparison-delta-neutral";
    }

    function comparisonIssueDeltaStyle(pair, value, field) {
      if (value == null || value === "") return {};
      const numeric = Number(value);
      if (!Number.isFinite(numeric) || numeric === 0) return {};
      const maxAbs = Math.max(
        0,
        ...(pair?.issue_type_rows || []).map((row) => Math.abs(Number(row?.[field] || 0))),
      );
      const ratio = maxAbs > 0 ? Math.min(Math.abs(numeric) / maxAbs, 1) : 0;
      const alpha = 0.10 + ratio * 0.30;
      return {
        backgroundColor: numeric < 0
          ? `rgba(22, 163, 74, ${alpha.toFixed(3)})`
          : `rgba(220, 38, 38, ${alpha.toFixed(3)})`,
      };
    }

    function comparisonIssueDeltaText(value, kind = "count") {
      if (value == null || value === "") return "—";
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) return "—";
      const formatted = kind === "rate"
        ? `${numeric > 0 ? "+" : ""}${(numeric * 100).toFixed(2)}pp`
        : `${numeric > 0 ? "+" : ""}${numeric}`;
      if (numeric < 0) return `${formatted} ↓ 优化`;
      if (numeric > 0) return `${formatted} ↑ 劣化`;
      return `${formatted} 持平`;
    }

    function isActiveHistoryStatus(status) {
      return status === "pending" || status === "running" || status === "rerunning";
    }

    function historyStatusLabel(status) {
      return ({
        pending: "等待中",
        running: "进行中",
        rerunning: "重跑中",
        done: "完成",
        completed: "完成",
        partial_completed: "部分完成",
        error: "失败",
        failed: "失败",
        cancelled: "取消",
      }[status] || status || "未知");
    }

    async function cancelHistoryTask(item) {
      if (!confirm(`确认中断「${item.dataset_name || item.task_id}」的批跑？已完成结果会保留。`)) return;
      const response = await fetch(`/api/eval/${item.task_id}/cancel`, { method: "POST" });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        alert("中断失败：" + (data.detail || "未知错误"));
        await loadHistory();
        return;
      }
      if (taskId.value === item.task_id) {
        await loadHistoryTask(item.task_id, false);
        runError.value = "用户手动中断批跑";
      }
      await loadHistory();
    }

    async function loadHistoryTask(id, scrollToResults = true) {
      if (loadingHistoryTaskId.value === id) return;
      if (historyTaskLoadController) historyTaskLoadController.abort("superseded");
      const controller = new AbortController();
      historyTaskLoadController = controller;
      loadingHistoryTaskId.value = id;
      const timeout = setTimeout(() => controller.abort("timeout"), 30_000);
      const keepRerunView = taskId.value === id && progressView.value === "rerun";
      try {
        const r = await fetch(`/api/history/${id}?compact=true`, { signal: controller.signal });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const d = await r.json();
        if (controller.signal.aborted) return;
        disconnectSSE();
        taskId.value = d.task_id || id;
        eventCursor.value = Math.max(0, Number(d.event_cursor) || 0);
        mode.value = d.mode === "operation" && d.options?.operation_layout === "multi_group"
          ? "operation_multi_group"
          : (d.mode || mode.value);
        if (scrollToResults) workspacePage.value = evaluationPageForMode(mode.value);
        datasetName.value = d.dataset_name || "";
        items.value = d.items || [];
        if (mode.value === "fact_check") {
          previewPage.value = 1;
          previewJumpPage.value = "";
          errors.value = [];
          if (scrollToResults) {
            // A restored preview must not be submitted using text from another batch.
            resetFactInputState();
            if (factPastePanel.value) factPastePanel.value.open = false;
            text.value = "";
            fileText.value = "";
            isJsonl.value = false;
          }
        }
        results.value = d.results || [];
        itemProgress.value = d.item_progress || {};
        progressEvents.value = normalizeProgressEvents(d.progress_events);
        summary.value = d.summary || null;
        total.value = Number.isFinite(Number(d.total))
          ? Number(d.total)
          : (items.value.length || results.value.length);
        progress.value = Number.isFinite(Number(d.done_total))
          ? Number(d.done_total)
          : results.value.length;
        running.value = isActiveHistoryStatus(d.status);
        runKind.value = d.active_rerun || d.status === "rerunning"
          ? "rerun"
          : d.active_append
            ? "append"
            : "initial";
        rerunProgress.value = Number(d.active_rerun?.done || 0);
        rerunTotal.value = Number(d.active_rerun?.total || 0);
        const latestRerun = (d.rerun_history || []).at(-1) || {};
        const restoredRerunIndices = d.active_rerun?.item_indices
          || latestRerun.item_indices
          || [];
        rerunProgressIndices.value = [...restoredRerunIndices];
        progressView.value = restoredRerunIndices.length
          && (d.active_rerun || d.status === "rerunning" || keepRerunView)
          ? "rerun"
          : "all";
        selectedRerunIndices.value = new Set();
        runError.value = d.status === "cancelled"
          ? (d.error || "任务已取消")
          : ["failed", "error"].includes(d.status)
            ? (d.error ? `评估出错：${d.error}` : "评估出错")
            : "";
        activeSkill.value = "";
        resultQuery.value = "";
        correctnessFilter.value = "";
        problemDimFilter.value = "";
        resultPage.value = 1;
        progressPage.value = 1;
        barChartRefs.value = [];
        const options = d.options || {};
        loadedTaskOptions.value = {
          ...options, version_info: d.version_info || options.version_info,
          standard_version: d.standard_version || options.standard_version,
          keyframe_versions: d.keyframe_versions || options.reused_keyframe_versions,
        };
        if (hasSearchSettings.value) selectedSearchProviderId.value = options.search_provider_id || "";
        forkKeyframeVersion.value = options.keyframe_version || "";
        forkStandardVersion.value = options.standard_version || "";
        executionMode.value = options.execution_mode || "full";
        versionName.value = "";
        versionScope.value = "all";
        versionPanelOpen.value = false;
        versionMode.value = "evaluate_only";
        if (Array.isArray(options.judges) && options.judges.length) selectedJudges.value = options.judges;
        if (options.visual_judge) visualJudge.value = options.visual_judge;
        if (options.model) selectedModel.value = options.model;
        const judgeBackend = options.judge_backend || {};
        selectedProviderId.value = judgeBackend.provider_id || "";
        selectedProviderModel.value = judgeBackend.model || "";
        if (isOperationBatch.value) applyBatchValues(options);
        else {
          rateLimitRequests.value = Number(options.request_rate_limit?.max_requests || 9);
          rateLimitWindowSeconds.value = Number(options.request_rate_limit?.window_seconds || 1);
        }
        if (mode.value === "operation" && !isMultiGroupMode.value) {
          await loadDatasetMaintenance(false);
        } else {
          datasetMaintenance.value = null;
        }
        renderCharts();
        if (running.value) connectSSE();
        if (scrollToResults) {
          nextTick(() => resultBrowser.value && resultBrowser.value.scrollIntoView({ behavior: "smooth", block: "start" }));
        }
      } catch (error) {
        if (controller.signal.reason === "superseded") return;
        const message = controller.signal.reason === "timeout"
          ? "历史记录加载超时，请稍后重试"
          : `历史记录加载失败：${error?.message || "未知错误"}`;
        alert(message);
      } finally {
        clearTimeout(timeout);
        if (historyTaskLoadController === controller) {
          historyTaskLoadController = null;
          loadingHistoryTaskId.value = "";
        }
      }
    }

    async function createTaskVersion(action, nextMode, overrides = {}) {
      if (!taskId.value || running.value || versionBusy.value) return;
      const scope = overrides.scope ?? versionScope.value;
      const name = overrides.name ?? versionName.value;
      const indices = scope === "selected" ? [...selectedRerunIndices.value].filter(index => (
        Number.isInteger(index) && index >= 0 && index < items.value.length
        && items.value[index]?.dataset_status !== "excluded"
      )).sort((a, b) => a - b) : null;
      if (indices && !indices.length) { alert("请先勾选需要创建新版本的题目"); return; }
      const count = indices ? indices.length : activeTaskItemCount.value;
      if (!count) { alert("当前任务没有可用题目"); return; }
      if (nextMode !== "extract_only" && selectedProviderId.value && !selectedProviderModel.value.trim()) {
        alert("请先选择本次评估使用的模型"); return;
      }
      const method = versionModes.find(option => option.value === nextMode);
      const invalid = batchValidationError() || requestRateLimitValidationError(requestRateLimitPayload());
      if (invalid) { alert(invalid); return; }
      if (!confirm(`确认创建独立的新任务？\n执行方式：${method?.label || nextMode}\n题目范围：${count} 条\n原任务的输入、抽帧和结果均保持不变。`)) return;
      versionBusy.value = true;
      try {
        const response = await fetch(`/api/eval/${taskId.value}/fork`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            action, execution_mode: nextMode, item_indices: indices, dataset_name: name.trim(),
            options: {
              concurrency: concurrency.value, eval_timeout_s: evalTimeout.value,
              request_rate_limit: requestRateLimitPayload(),
              ...operationVersionOptions(nextMode, overrides.keyframeVersion ?? forkKeyframeVersion.value,
                overrides.standardVersion ?? forkStandardVersion.value),
              judge_backend: selectedProviderId.value ? {
                provider_id: selectedProviderId.value, model: selectedProviderModel.value,
              } : null,
            },
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        await loadHistoryTask(data.task_id, false);
        loadHistory();
      } catch (error) { alert(`创建新版本失败：${error?.message || "未知错误"}`); }
      finally { versionBusy.value = false; }
    }

    async function startTaskVersion() {
      await createTaskVersion(selectedVersionMode.value.action, selectedVersionMode.value.value);
    }

    async function evaluatePreparedFrames() {
      if (loadedTaskOptions.value.execution_mode !== "extract_only") return;
      // The quick action always uses the whole task, independently of the new-version form.
      await createTaskVersion("reuse_frames", "evaluate_only", { scope: "all", name: "", standardVersion: "" });
    }

    function exportCsv() {
      window.open(`/api/eval/${taskId.value}/export?format=csv`);
    }
    function exportJson() {
      window.open(`/api/eval/${taskId.value}/export?format=json`);
    }
    function exportJsonl() {
      window.open(`/api/eval/${taskId.value}/export?format=jsonl`);
    }
    function exportXlsx() {
      window.open(`/api/eval/${taskId.value}/export?format=xlsx`);
    }
    function exportHtml() {
      window.open(`/api/eval/${encodeURIComponent(taskId.value)}/export?format=html`, "_blank", "noopener");
    }
    function exportFrames() {
      window.open(`/api/eval/${taskId.value}/export?format=frames_zip`);
    }
    function resultWarnings(result) {
      const index = Number(result?.index);
      const item = Number.isInteger(index) && index >= 0 ? items.value[index] : null;
      return [...new Set([
        ...(result?.input_warnings || item?.input_warnings || []),
        ...(result?.video_prepare_warnings || item?.video_prepare_warnings || []),
      ].filter(Boolean).map(String))];
    }
    function itemArtifactUrl(result, format) {
      const index = Number(result && result.index);
      if (!taskId.value || !Number.isInteger(index) || index < 0) return "";
      if (format === "video") {
        const raw = String(items.value[index]?.video_path || items.value[index]?.source_data?.video_path || "").trim();
        if (/^https?:\/\//i.test(raw)) return raw;
      }
      return `/api/eval/${taskId.value}/items/${index}/export?format=${encodeURIComponent(format)}`;
    }

    function itemVideoIsRemote(result) {
      return /^https?:\/\//i.test(itemArtifactUrl(result, "video"));
    }

    function itemVideoLinks(result) {
      const index = Number(result?.index);
      const variants = items.value[index]?.group_variants || [];
      if (!variants.length) return [{ url: itemArtifactUrl(result, "video"), remote: itemVideoIsRemote(result), label: "" }];
      return variants.map((variant, groupIndex) => {
        const raw = String(variant.item?.video_path || "").trim();
        const remote = /^https?:\/\//i.test(raw);
        return {
          url: remote ? raw : `/api/eval/${taskId.value}/items/${index}/export?format=video&group_index=${groupIndex}`,
          remote, label: variant.group_name || variant.group_id || `组 ${groupIndex+1}`,
        };
      });
    }

    function resultQueryImageCount(result) {
      const explicit = Number(result?.query_image_count);
      if (Number.isInteger(explicit) && explicit > 0) return explicit;
      return Array.isArray(result?.query_images) ? result.query_images.length : 0;
    }

    function queryImagePreviewUrl(result, imageIndex = 0) {
      const base = itemArtifactUrl(result, "query_image");
      return base ? `${base}&image_index=${Math.max(0, Number(imageIndex) || 0)}` : "";
    }

    function openQueryImagePreview(event, result) {
      resultQueryImagePreviewItemIndex.value = Number(result.index);
      resultQueryImagePreviewIndex.value = 0;
      const dialog = event?.currentTarget?.nextElementSibling;
      if (dialog && typeof dialog.showModal === "function") dialog.showModal();
    }

    function moveResultQueryImagePreview(result, offset) {
      const count = resultQueryImageCount(result);
      if (!count) return;
      resultQueryImagePreviewIndex.value = (
        resultQueryImagePreviewIndex.value + offset + count
      ) % count;
    }

    function resultQueryImageFilename(result, imageIndex = resultQueryImagePreviewIndex.value) {
      const path = Array.isArray(result?.query_images)
        ? result.query_images[imageIndex]
        : "";
      return String(path || "").split(/[\\/]/).pop() || `图片 ${imageIndex + 1}`;
    }

    function closeQueryImagePreview(event) {
      const dialog = event?.currentTarget?.closest("dialog");
      if (dialog && typeof dialog.close === "function") dialog.close();
    }

    function isRerunSelected(result) {
      return selectedRerunIndices.value.has(Number(result?.index));
    }

    function setRerunSelected(result, checked) {
      const index = Number(result?.index);
      if (!Number.isInteger(index) || index < 0) return;
      const next = new Set(selectedRerunIndices.value);
      if (checked) next.add(index);
      else next.delete(index);
      selectedRerunIndices.value = next;
    }

    function togglePagedRerunSelection(checked) {
      const next = new Set(selectedRerunIndices.value);
      pagedResults.value.forEach((result) => {
        const index = Number(result?.index);
        if (!Number.isInteger(index) || index < 0) return;
        if (checked) next.add(index);
        else next.delete(index);
      });
      selectedRerunIndices.value = next;
    }

    function selectFailedResults() {
      const extractOnly = loadedTaskOptions.value.execution_mode === "extract_only";
      const failedResultIndices = results.value
        .filter((result) => Boolean(result?.error) || (
          !extractOnly && ["error", "failed", "not_evaluated"].includes(result?.evaluation_status)
        ) || (
          isMultiGroupMode.value
          && (result?.group_results || []).some((group) => group?.evaluation_status === "error")
        ))
        .map((result) => Number(result.index));
      selectedRerunIndices.value = new Set(
        [...failedResultIndices, ...unfinishedRerunRows.value.map((row) => row.index)]
          .filter((index) => Number.isInteger(index) && index >= 0 && index < items.value.length
            && items.value[index]?.dataset_status !== "excluded"),
      );
    }

    function clearRerunSelection() {
      selectedRerunIndices.value = new Set();
    }

    async function startRerun(rawIndices) {
      if (!taskId.value || running.value || versionBusy.value) return;
      const indices = [...new Set(rawIndices)]
        .map(Number)
        .filter((index) => Number.isInteger(index) && index >= 0)
        .sort((a, b) => a - b);
      if (!indices.length) {
        alert("请先选择需要重跑的条目");
        return;
      }
      if (selectedProviderId.value && !selectedProviderModel.value.trim()) {
        alert("请先选择本次重跑使用的模型");
        return;
      }
      const requestRateLimit = requestRateLimitPayload();
      const requestRateLimitError = batchValidationError() || requestRateLimitValidationError(requestRateLimit);
      if (requestRateLimitError) {
        alert(requestRateLimitError);
        return;
      }
      const rerunBackend = selectedProviderId.value ? {
        provider_id: selectedProviderId.value,
        model: selectedProviderModel.value.trim(),
      } : null;
      const rerunBackendLabel = selectedProvider.value
        ? `${selectedProvider.value.name} / ${selectedProviderModel.value.trim()}`
        : "角色默认配置";
      if (!confirm(
        `确认重跑选中的 ${indices.length} 条数据？\n`
        + `本次使用：${rerunBackendLabel}\n`
        + `请求限速：每 ${requestRateLimit.window_seconds} 秒最多 ${requestRateLimit.max_requests} 次\n`
        + "新结果会自动合并到当前历史任务。",
      )) return;
      runError.value = "";
      let response;
      try {
        response = await fetch(`/api/eval/${taskId.value}/rerun`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            item_indices: indices,
            judge_backend: rerunBackend,
            ...(isOperationBatch.value ? { concurrency: concurrency.value, eval_timeout_s: evalTimeout.value } : {}),
            request_rate_limit: requestRateLimit,
            ...(hasSearchSettings.value ? { search_provider_id: selectedSearchProviderId.value } : {}),
          }),
        });
      } catch (error) {
        alert("重跑启动失败：" + (error?.message || "网络错误"));
        return;
      }
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        alert("重跑启动失败：" + providerApiErrorText(data, `HTTP ${response.status}`));
        return;
      }
      const nextProgress = { ...itemProgress.value };
      indices.forEach((index) => {
        nextProgress[index] = {
          ...(nextProgress[index] || {}),
          item_index: index,
          item_id: items.value[index]?.id || `q${index}`,
          status: "pending",
          percent: 0,
          message: "等待重跑",
          stage_rank: 0,
          started_at: null,
          finished_at: null,
        };
      });
      itemProgress.value = nextProgress;
      runKind.value = "rerun";
      rerunProgress.value = 0;
      rerunTotal.value = indices.length;
      rerunProgressIndices.value = [...indices];
      setProgressView("rerun");
      running.value = true;
      clearRerunSelection();
      connectSSE();
      await loadHistory();
    }

    function rerunOne(result) {
      const index = Number(result?.index);
      if (Number.isInteger(index) && index >= 0) startRerun([index]);
    }

    function emptySearchProviderForm() {
      return {
        id: "", name: "", kind: "tavily", base_url: "", endpoint_id: "", auth_id: "", paramsText: "", query: "",
        api_key: "", topk: 3, max_concurrency: 8, enabled: true,
      };
    }

    async function searchProviderRequest(path = "", method = "GET", payload) {
      const response = await fetch("/api/search-providers" + path, {
        method,
        ...(payload ? {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        } : {}),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(providerApiErrorText(data, "HTTP " + response.status));
      return data;
    }

    async function runSearchProviderAction(action) {
      searchProviderBusy.value = true;
      searchProviderMessage.value = "";
      searchProviderError.value = false;
      try {
        await action();
      } catch (error) {
        searchProviderError.value = true;
        searchProviderMessage.value = error.message;
      } finally {
        searchProviderBusy.value = false;
      }
    }

    async function refreshSearchProviders() {
      const data = await searchProviderRequest();
      searchProviders.value = data.items || [];
    }

    function editSearchProvider(provider) {
      searchProviderForm.value = provider ? {
        ...emptySearchProviderForm(),
        id: provider.id,
        name: provider.name,
        kind: provider.kind,
        base_url: provider.base_url || "",
        endpoint_id: provider.endpoint_id || "",
        auth_id: provider.auth_id || "",
        paramsText: JSON.stringify(provider.params || {}, null, 2),
        topk: provider.topk ?? 3,
        max_concurrency: provider.max_concurrency ?? 8,
        enabled: provider.enabled,
      } : emptySearchProviderForm();
    }

    function resetSearchProviderParams() {
      searchProviderForm.value.paramsText = JSON.stringify(searchParamTemplates[searchProviderForm.value.kind] || {}, null, 2);
    }

    function changeSearchProviderKind() {
      searchProviderForm.value.base_url = "";
      searchProviderForm.value.endpoint_id = "";
      searchProviderForm.value.auth_id = "";
      searchProviderForm.value.api_key = "";
      resetSearchProviderParams();
    }

    function searchProviderPayload() {
      const { id, paramsText, query, ...payload } = searchProviderForm.value;
      try {
        payload.params = payload.kind === "tavily" ? {} : JSON.parse(paramsText.trim() || "{}");
        if (!payload.params || Array.isArray(payload.params) || typeof payload.params !== "object") {
          throw new Error();
        }
      } catch {
        throw new Error("请求体模板必须是有效的 JSON 对象。");
      }
      return { id, query, payload };
    }

    async function saveSearchProvider() {
      await runSearchProviderAction(async () => {
        const { id, payload } = searchProviderPayload();
        await searchProviderRequest(id ? "/" + encodeURIComponent(id) : "", id ? "PUT" : "POST", payload);
        editSearchProvider();
        await refreshSearchProviders();
        searchProviderMessage.value = "已保存，下次启动评估时生效。";
      });
    }

    function moveSearchProvider(provider, direction) {
      return runSearchProviderAction(async () => {
        const data = await searchProviderRequest("/" + encodeURIComponent(provider.id) + "/move", "POST", { direction });
        searchProviders.value = data.items;
        searchProviderMessage.value = "已保存检索顺序，下次启动评估时生效。";
      });
    }

    async function deleteSearchProvider(provider) {
      if (!confirm("确定删除搜索服务「" + provider.name + "」？")) return;
      await runSearchProviderAction(async () => {
        await searchProviderRequest("/" + encodeURIComponent(provider.id), "DELETE");
        if (selectedSearchProviderId.value === provider.id) selectedSearchProviderId.value = "";
        if (searchProviderForm.value.id === provider.id) editSearchProvider();
        await refreshSearchProviders();
        searchProviderMessage.value = "搜索服务已删除。";
      });
    }

    async function runSearchProviderTest(path, payload) {
      await runSearchProviderAction(async () => {
        searchProviderMessage.value = "正在测试检索连通性…";
        const data = await searchProviderRequest(path, "POST", typeof payload === "function" ? payload() : payload);
        const result = data.count ? data.count + " 条结果" : "未返回搜索结果";
        searchProviderMessage.value = "连接成功：" + result + " · " + data.elapsed_ms + " ms";
      });
    }

    function testSearchProvider(provider) {
      return runSearchProviderTest("/" + encodeURIComponent(provider.id) + "/test");
    }

    function testSearchProviderDraft() {
      return runSearchProviderTest("/test", () => {
        const { id, query, payload } = searchProviderPayload();
        const { kind, base_url, endpoint_id, auth_id, params, api_key } = payload;
        return { provider_id: id, kind, base_url, endpoint_id, auth_id, params, api_key, query };
      });
    }

    watch(mode, current => {
      if (["single", "fact_check"].includes(current)) runSearchProviderAction(refreshSearchProviders);
      else {
        searchManagerOpen.value = false;
        editSearchProvider();
      }
    });
    watch(searchManagerOpen, open => {
      if (!open) editSearchProvider();
    });

    async function loadProviders(applySavedDefault = false) {
      try {
        const response = await fetch("/api/llm-providers");
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        llmProviders.value = data.items || [];
        defaultProviderBackend.value = data.default_backend || null;
        if (applySavedDefault && data.default_backend?.valid) {
          selectedProviderId.value = data.default_backend.provider_id || "";
          onProviderChange();
          selectedProviderModel.value = data.default_backend.model || selectedProviderModel.value;
        } else if (applySavedDefault && data.default_backend && !data.default_backend.valid) {
          providerError.value = true;
          providerMessage.value = `默认模型服务不可用：${data.default_backend.error || "配置无效"}`;
        }
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `模型服务加载失败：${error?.message || "未知错误"}`;
      }
    }

    async function saveProviderDefault() {
      const providerId = selectedProviderId.value.trim();
      const model = selectedProviderModel.value.trim();
      if (!providerId || !model || providerDefaultBusy.value) return;
      providerDefaultBusy.value = true;
      providerError.value = false;
      providerMessage.value = "正在保存默认模型服务…";
      try {
        const response = await fetch("/api/llm-providers/default", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider_id: providerId, model }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        defaultProviderBackend.value = data.default_backend || null;
        providerMessage.value = `默认模型服务已保存：${selectedProvider.value?.name || providerId} / ${model}`;
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `默认设置保存失败：${error?.message || "未知错误"}`;
      } finally {
        providerDefaultBusy.value = false;
      }
    }

    async function clearProviderDefault() {
      if (providerDefaultBusy.value) return;
      providerDefaultBusy.value = true;
      providerError.value = false;
      providerMessage.value = "正在清除默认模型服务…";
      try {
        const response = await fetch("/api/llm-providers/default", {
          method: "DELETE",
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        defaultProviderBackend.value = null;
        providerMessage.value = "已清除默认模型服务；未显式选择时将使用角色配置。";
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `清除默认设置失败：${error?.message || "未知错误"}`;
      } finally {
        providerDefaultBusy.value = false;
      }
    }

    function newProvider() {
      providerForm.value = emptyProviderForm();
      providerManagerOpen.value = true;
      providerMessage.value = "";
    }

    function editProvider(provider) {
      if (!provider || provider.builtin) return;
      providerForm.value = {
        id: provider.id,
        name: provider.name,
        base_url: provider.base_url,
        models_text: (provider.models || []).join("\n"),
        default_model: provider.default_model || "",
        api_key: "",
        rate_limit_requests: Number(provider.rate_limit_requests || 9),
        rate_limit_window_s: Number(provider.rate_limit_window_s || 1),
        enabled: provider.enabled !== false,
        editing: true,
      };
      providerManagerOpen.value = true;
      providerMessage.value = "API Key 留空会保留当前密钥。";
      providerError.value = false;
    }

    function providerPayload() {
      const models = String(providerForm.value.models_text || "")
        .split(/[\n,，]+/)
        .map((item) => item.trim())
        .filter((item, index, all) => item && all.indexOf(item) === index);
      return {
        id: String(providerForm.value.id || "").trim(),
        name: String(providerForm.value.name || "").trim(),
        base_url: String(providerForm.value.base_url || "").trim(),
        models,
        default_model: String(providerForm.value.default_model || "").trim(),
        api_key: String(providerForm.value.api_key || "").trim() || null,
        rate_limit_requests: Math.trunc(Number(providerForm.value.rate_limit_requests)),
        rate_limit_window_s: Number(providerForm.value.rate_limit_window_s),
        enabled: providerForm.value.enabled !== false,
      };
    }

    async function saveProvider() {
      if (providerBusy.value) return;
      const payload = providerPayload();
      if (!payload.id || !payload.name || !payload.base_url) {
        providerError.value = true;
        providerMessage.value = "请填写 Provider ID、名称和 Base URL。";
        return;
      }
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(payload.id)) {
        providerError.value = true;
        providerMessage.value = "Provider ID 仅支持 1–64 位字母、数字、下划线和连字符，不能包含中文、空格或点号。";
        return;
      }
      if (!/^https?:\/\//i.test(payload.base_url)) {
        providerError.value = true;
        providerMessage.value = "Base URL 必须以 http:// 或 https:// 开头。";
        return;
      }
      if (!Number.isInteger(payload.rate_limit_requests) || payload.rate_limit_requests < 1 || payload.rate_limit_requests > 10000) {
        providerError.value = true;
        providerMessage.value = "请求限速次数必须是 1–10000 的整数。";
        return;
      }
      if (!Number.isFinite(payload.rate_limit_window_s) || payload.rate_limit_window_s < 0.1 || payload.rate_limit_window_s > 3600) {
        providerError.value = true;
        providerMessage.value = "请求限速时间窗口必须在 0.1–3600 秒之间。";
        return;
      }
      providerBusy.value = true;
      providerMessage.value = "";
      try {
        const editing = providerForm.value.editing;
        const url = editing
          ? `/api/llm-providers/${encodeURIComponent(payload.id)}`
          : "/api/llm-providers";
        const response = await fetch(url, {
          method: editing ? "PUT" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        await loadProviders();
        selectedProviderId.value = data.provider.id;
        selectedProviderModel.value = data.provider.default_model || data.provider.models?.[0] || "";
        if (!(isOperationBatch.value && batchDefaults.value?.saved)) {
          rateLimitRequests.value = Number(data.provider.rate_limit_requests || 9);
          rateLimitWindowSeconds.value = Number(data.provider.rate_limit_window_s || 1);
        }
        providerForm.value = emptyProviderForm();
        providerError.value = false;
        providerMessage.value = "模型服务已保存。";
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `保存失败：${error?.message || "未知错误"}`;
      } finally {
        providerBusy.value = false;
      }
    }

    async function deleteProvider(provider) {
      if (!provider || provider.builtin || providerBusy.value) return;
      if (!confirm(`确认删除模型服务「${provider.name}」？历史任务将无法使用它重跑。`)) return;
      providerBusy.value = true;
      try {
        const response = await fetch(`/api/llm-providers/${encodeURIComponent(provider.id)}`, {
          method: "DELETE",
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        if (selectedProviderId.value === provider.id) {
          selectedProviderId.value = "";
          selectedProviderModel.value = "";
        }
        await loadProviders();
        providerError.value = false;
        providerMessage.value = "模型服务已删除。";
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `删除失败：${error?.message || "未知错误"}`;
      } finally {
        providerBusy.value = false;
      }
    }

    async function testProvider(provider = selectedProvider.value) {
      if (!provider || providerBusy.value) {
        providerError.value = true;
        providerMessage.value = "请先选择一个模型服务。";
        return;
      }
      const model = provider.id === selectedProviderId.value
        ? selectedProviderModel.value
        : provider.default_model;
      providerBusy.value = true;
      providerError.value = false;
      providerMessage.value = "正在测试连接…";
      try {
        const response = await fetch(
          `/api/llm-providers/${encodeURIComponent(provider.id)}/test`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model }),
          },
        );
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(
          providerApiErrorText(data, `HTTP ${response.status}`),
        );
        providerMessage.value = `连接成功：${data.model}，耗时 ${data.latency_s}s，响应 ${data.response || "(空)"}`;
      } catch (error) {
        providerError.value = true;
        providerMessage.value = `连接失败：${error?.message || "未知错误"}`;
      } finally {
        providerBusy.value = false;
      }
    }

    function applyPipelineSnapshot(config) {
      const snapshot = {
        download_concurrency: config.download_concurrency,
        extraction_concurrency: config.extraction_concurrency,
        model_concurrency: config.model_concurrency,
      };
      pipelineConfig.value = { ...snapshot };
      pipelineAppliedConfig.value = { ...snapshot };
    }

    function operationVersionOptions(execution, keyframes, standard) {
      return {
        ...(execution !== "evaluate_only" && keyframes ? { keyframe_version: keyframes } : {}),
        ...(execution !== "extract_only" && standard ? { standard_version: standard } : {}),
      };
    }

    function operationVersionLabel(version) {
      return version.updated_at ? `${version.name} · ${version.updated_at}` : version.name;
    }

    function operationVersionLabelById(kind, id) {
      if (!id) return "";
      const version = operationVersions.value[kind].find(entry => entry.id === id || entry.aliases?.includes(id));
      return version ? operationVersionLabel(version) : id;
    }

    function defaultOperationVersionLabel(kind) {
      const defaults = operationVersions.value.defaults;
      const id = kind === "keyframes" ? defaults.keyframe_version : defaults.standard_version;
      return `跟随默认（${operationVersionLabelById(kind, id) || "读取中"}）`;
    }

    function historyVersionLabel(item, kind, id) {
      if (!id) return "未记录";
      const entry = operationVersions.value[kind].find(v => v.id === id || v.aliases?.includes(id));
      const saved = item.version_info?.[id] || item.version_info?.[entry?.id];
      return saved ? operationVersionLabel(saved) : (entry?.name || id);
    }

    function historyStandardVersionLabel(item) {
      return item.execution_mode === "extract_only" ? "未执行"
        : historyVersionLabel(item, "standards", item.standard_version);
    }

    function historyKeyframeVersionLabel(item) {
      const reused = item.execution_mode === "evaluate_only";
      const ids = !reused && item.keyframe_version ? [item.keyframe_version] : (item.keyframe_versions || []);
      const label = [...new Set(ids.map(id => historyVersionLabel(item, "keyframes", id)))].join(" / ");
      return reused ? `复用 · ${label || "版本未记录"}` : (label || "未记录");
    }

    async function loadOperationVersions() {
      try {
        const response = await fetch("/api/operation/versions", { cache: "no-store" });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        operationVersions.value = data;
        versionDefaultsDraft.value = { ...data.defaults };
      } catch (error) {
        versionCatalogError.value = true;
        versionCatalogMessage.value = `无法读取版本清单：${error.message}`;
      }
    }

    async function showStandard(version) {
      viewedStandard.value = version;
      standardDetails.value = null;
      if (!version) return;
      try {
        const response = await fetch(`/api/operation/versions/standards/${encodeURIComponent(version)}`, { cache: "no-store" });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        if (viewedStandard.value === version) standardDetails.value = data;
      } catch (error) {
        if (viewedStandard.value !== version) return;
        versionCatalogError.value = true;
        versionCatalogMessage.value = `无法读取标准：${error.message}`;
      }
    }

    async function openOperationVersions() {
      workspacePage.value = "operation-versions";
      versionCatalogMessage.value = "";
      versionCatalogError.value = false;
      await loadOperationVersions();
      await showStandard(operationVersions.value.defaults.standard_version);
    }

    async function saveOperationVersionDefaults() {
      versionDefaultsBusy.value = true;
      versionCatalogMessage.value = "";
      versionCatalogError.value = false;
      try {
        const response = await fetch("/api/operation/versions/defaults", {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(versionDefaultsDraft.value),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        operationVersions.value = { ...operationVersions.value, defaults: data.defaults };
        versionDefaultsDraft.value = { ...data.defaults };
        versionCatalogMessage.value = "默认版本已保存，仅影响未指定版本的新任务。";
      } catch (error) {
        versionCatalogError.value = true;
        versionCatalogMessage.value = `保存失败：${error.message}`;
      } finally {
        versionDefaultsBusy.value = false;
      }
    }

    async function refreshPipelineConfig() {
      pipelineBusy.value = true;
      pipelineMessage.value = "";
      pipelineError.value = false;
      try {
        const response = await fetch("/api/operation/pipeline-config", { cache: "no-store" });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        applyPipelineSnapshot(data);
        pipelineMessage.value = "已读取当前服务配置。";
      } catch (error) {
        pipelineError.value = true;
        pipelineMessage.value = `读取失败：${error?.message || "未知错误"}`;
      } finally {
        pipelineBusy.value = false;
      }
    }

    async function savePipelineConfig() {
      const values = pipelineConfig.value;
      const valid = ["download_concurrency", "extraction_concurrency", "model_concurrency"].every(key =>
        Number.isInteger(values[key]) && values[key] >= (key === "download_concurrency" ? 1 : 0) && values[key] <= 128,
      );
      pipelineError.value = !valid;
      if (!valid) {
        pipelineMessage.value = "视频下载并发需为 1–128 的整数；抽帧、模型评估并发需为 0–128 的整数。";
        return;
      }
      pipelineBusy.value = true;
      pipelineMessage.value = "";
      try {
        const response = await fetch("/api/operation/pipeline-config", {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(values),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(providerApiErrorText(data));
        applyPipelineSnapshot(data.config);
        pipelineMessage.value = "已生效并保存。所有批跑的后续阶段按新上限调度，已开始的阶段不会被中断。";
      } catch (error) {
        pipelineError.value = true;
        pipelineMessage.value = `保存失败：${error?.message || "未知错误"}`;
      } finally {
        pipelineBusy.value = false;
      }
    }

    onMounted(async () => {
      progressClockTimer = window.setInterval(() => {
        clockNow.value = Date.now();
      }, 1000);
      const r = await fetch("/api/config");
      const d = await r.json();
      judges.value = d.judges;
      models.value = d.models;
      if (d.operation_pipeline) applyPipelineSnapshot(d.operation_pipeline);
      batchDefaults.value = d.operation_batch;
      if (isOperationBatch.value && !taskId.value) restoreBatchDefaults();
      selectedJudges.value = defaultJudgeSelection(mode.value);
      selectedModel.value = d.models[0] || "";
      await Promise.all([loadProviders(true), loadOperationVersions()]);
      loadHistory();
    });

    onUnmounted(() => {
      disconnectSSE();
      releaseAllQueryImagePreviews();
      if (progressClockTimer != null) window.clearInterval(progressClockTimer);
    });

    return {
      workspacePage, operationPages, openEvaluationPage, openOperationPage,
      mode, modeLabel, historyModeLabel, isVideoMode, isMultiGroupMode, hasSearchSettings, factRelevanceLabels, factTruthfulnessLabels, factFindingLabels, factReasonLabels, factSearchCalls, factSearchStatusLabels, text, items, errors, judges, visibleJudges, models, selectedJudges, visualJudge, selectedModel, datasetName,
      llmProviders, selectedProviderId, selectedProviderModel, selectedProvider,
      defaultProviderBackend, providerDefaultBusy, selectedProviderIsDefault,
      defaultJudgeBaseUrl, defaultJudgeModel,
      selectedProviderModels, providerModelOptions, providerManagerOpen, providerForm, providerBusy,
      providerMessage, providerError, onProviderChange, loadProviders, newProvider,
      editProvider, saveProvider, deleteProvider, testProvider,
      saveProviderDefault, clearProviderDefault,
      searchProviders, enabledSearchProviders, selectedSearchProviderId, searchManagerOpen,
      searchKindLabels,
      searchProviderBusy, searchProviderMessage, searchProviderError, searchProviderForm,
      changeSearchProviderKind, resetSearchProviderParams,
      moveSearchProvider,
      editSearchProvider, saveSearchProvider, deleteSearchProvider, testSearchProvider, testSearchProviderDraft,
      concurrency, rateLimitRequests, rateLimitWindowSeconds, evalTimeout,
      batchDefaults, batchSaving, batchMessage, saveBatchDefaults, restoreBatchDefaults, isOperationBatch,
      executionMode, versionBusy, versionName, versionScope, versionPanelOpen, versionMode,
      operationVersions, selectedKeyframeVersion, selectedStandardVersion, forkKeyframeVersion, forkStandardVersion,
      operationVersionLabel, operationVersionLabelById, defaultOperationVersionLabel, historyKeyframeVersionLabel, historyStandardVersionLabel,
      versionDefaultsDraft, viewedStandard, standardDetails, standardRuleSections, versionDefaultsBusy,
      versionCatalogMessage, versionCatalogError, openOperationVersions, showStandard, saveOperationVersionDefaults,
      versionModes, selectedVersionMode, activeTaskItemCount, selectedVersionItemCount,
      startTaskVersion, evaluatePreparedFrames,
      loadedTaskOptions,
      pipelineConfig, pipelineBusy, pipelineMessage, pipelineError, pipelineDirty,
      savePipelineConfig, refreshPipelineConfig,
      running, progress, total, results, summary, taskId, runError,
      submitMode, appendTargetTaskId, appendTargetMeta, appendTargetCandidates, selectedAppendTarget,
      appendMergePreview, appendConflictResolutions, unresolvedAppendConflictCount, appendPreviewing,
      appendNewSelections, selectedAppendNewCount, allAppendNewSelected, appendPreviewTab,
      appendNewPreviewPage, appendNewPreviewPageSize, appendNewPreviewPageCount,
      pagedAppendNewPreviewItems,
      operationStatistics, visibleOperationIssueStats, issueStatsExpanded,
      runKind, rerunProgress, rerunTotal, rerunProgressIndices, progressView,
      hasRerunProgress, visibleProgressRows, selectedRerunIndices,
      selectedRerunCount, unfinishedRerunRows, allPagedResultsSelected,
      itemProgress, progressEvents, progressRows, pagedProgressRows, progressStages,
      historyItems, pagedHistoryItems, historyNoteDrafts, historyNoteEditing, loadingHistory, loadingHistoryTaskId, historyTotal, pageSize, historyLoadError, factHistoryScope,
      comparisonSelectedItems, comparisonSelectedList, comparisonSelectedCount,
      comparisonBaselineTaskId, comparisonSources, comparisonControlSourceId,
      comparisonImporting, comparisonImportError, comparisonCanGenerate,
      comparisonUploads, comparisonUploadsPage, comparisonUploadsPageSize,
      comparisonUploadsTotal, comparisonUploadsPageCount, comparisonUploadsLoading,
      comparisonUploadsError, comparisonUploadBusy,
      historyComparison, historyComparisonLoading, historyComparisonError,
      historyPage, historyPageSize, historyPageCount, historyJumpPage,
      datasetMaintenance, datasetMaintenanceLoading, datasetMaintenanceError,
      datasetMaintenanceSelected, datasetMaintenanceQuery, datasetMaintenanceStatus,
      datasetMaintenancePage, datasetMaintenancePageSize, datasetMaintenancePageCount,
      filteredDatasetMaintenanceItems, pagedDatasetMaintenanceItems,
      selectedDatasetActiveCount, selectedDatasetExcludedCount,
      opPage, opPageSize, opPageCount, opJumpPage,
      hasImportedOperationDataset, importedDatasetSelections,
      importedDatasetPreviewRows, pagedImportedDatasetPreviewRows,
      selectedImportedDatasetCount, allImportedDatasetSelected,
      importedPreviewPage, importedPreviewPageSize, importedPreviewPageCount,
      previewPage, previewPageCount, previewJumpPage, factInputFile, factPastePanel, factInputSource, factInputLoading, factInputError,
      factInputRevision, replaceFactInput, importFactFile, onFactPasteInput, parseFactPaste,
      factPreviewDialog, factPreviewEntry, openFactPreview,
      progressPage, progressPageCount, progressJumpPage,
      resultJumpPage,
      pieChart, barChartRefs, resultBrowser, expandedQuery, detailTab, toggleQuery, moveQuery, setBarRef, renderCharts, uploadAnswerImage,
      activeSkill, resultQuery, correctnessFilter, problemDimFilter, resultPage, resultPageSize, resultQueryImagePreviewIndex, resultQueryImagePreviewItemIndex,
      skillTabs, rubricDims, filteredResults, pagedResults, pageCount, resultPageOffset, hasConversationResults, resultConversationHeading, resultTurnLabel, resultTableWidth, resultActionWidths, fallbackStat,
      operationGroups, groupAlignment, groupAligning, multiGroupColumns, multiGroupResult, displayArray, groupRoleLabel,
      formatHint, placeholder, previewKeys, pagedPreviewItems, skillOverviewRows, resultCols, opItems, pagedOpItems, opPreparing, datasetImportSummary, datasetImportWarnings, canSubmit, formatOptionalTaskTime, formatAttachmentUrls,
      trunc, switchMode, onFile, onOpManifestFile, clearImportedOperationDataset,
      setAllImportedDatasetSelections, setImportedPreviewPage,
      onOperationGroupFile, addOperationGroup, removeOperationGroup, alignOperationGroups, importWarningIds, doParse, submit, cell, cellTitle, isNA, columnWidth, isFrozenResultColumn, frozenResultColumnStyle, exportCsv, exportJson, exportJsonl, exportXlsx, exportFrames, resultWarnings, itemArtifactUrl, itemVideoIsRemote, resultQueryImageCount, queryImagePreviewUrl, resultQueryImageFilename, openQueryImagePreview, closeQueryImagePreview, moveResultQueryImagePreview, addOpItem, removeOpItem, onOpVideo, onQueryImage, removeQueryImage, onOpDrop,
      loadHistory, loadHistoryTask, delHistory, cancelHistoryTask,
      loadDatasetMaintenance, datasetStatusLabel, datasetEvaluationStatusLabel,
      datasetBatchStatusLabel, datasetChangeActionLabel, isDatasetMaintenanceSelected,
      setDatasetMaintenanceSelected, togglePagedDatasetMaintenanceSelection,
      clearDatasetMaintenanceSelection, changeDatasetItemStatus,
      rollbackDatasetBatch, datasetBatchExportUrl, changeDatasetMaintenancePage,
      canAppendHistoryItem, selectAppendTarget, onAppendTargetChange, clearAppendTarget,
      onSubmitModeChange,
      clearAppendConflictPreview, setAllAppendConflictResolutions,
      setAllAppendNewSelections, setAppendNewPreviewPage,
      formatAppendPreviewImages, formatAppendPreviewTimeRange,
      appendEvaluationStatusLabel, confirmAppendMerge,
      canCompareHistoryItem, isHistoryComparisonSelected, toggleHistoryComparisonItem,
      clearHistoryComparisonSelection, addSelectedHistoryComparisonSources,
      openComparisonPage, openComparisonFromHistory, onComparisonResultFile,
      loadComparisonUploads, addComparisonUpload, isComparisonUploadAdded,
      editComparisonUpload, saveComparisonUpload, deleteComparisonUpload,
      removeComparisonSource, moveComparisonSource, clearComparisonSources,
      beginComparisonSourceNameEdit, saveComparisonSourceName,
      cancelComparisonSourceNameEdit, comparisonSourceRoleLabel,
      itemVideoLinks, showResourceColumns,
      generateHistoryComparison, exportHistoryComparison, exportHtml,
      comparisonCorrectnessCount, comparisonIsBestOkRate, changeComparisonScope,
      comparisonPairChangeClass, comparisonPairChangeLabel, comparisonIssueRows,
      comparisonIssueDeltaClass, comparisonIssueDeltaStyle, comparisonIssueDeltaText,
      editHistoryNote, cancelHistoryNote, saveHistoryNote, formatTime, formatHistoryDuration,
      isActiveHistoryStatus, historyStatusLabel,
      isRerunSelected, setRerunSelected, togglePagedRerunSelection,
      selectFailedResults, clearRerunSelection, startRerun, rerunOne,
      selectSkill, drillDownDimension, clearDimensionDrillDown, resetResultPage, changePage,
      changePreviewPage, changeProgressPage, setProgressView, changeOpPage, changeHistoryPage,
      changeResultPageSize, changeHistoryPageSize, paginationPages, setTablePage, jumpTablePage,
      progressStageClass, progressDisplay, progressStageLabel, progressStatusClass,
      progressMeta, formatProgressEventTime, progressEventMeta, progressEventMessage,
      hasProgressEventDetails, progressEventDetailSummary, progressEventDetailText,
      scrollProgressLog,
      formatProgressElapsed, shortRequestId, copyRequestId,
      cellTooltip, showCellTooltip, scheduleHideCellTooltip, keepCellTooltip, hideCellTooltip,
      knowledgePublished, knowledgeDraft, knowledgeCategoryKey, knowledgeHasDraft, knowledgeBusy,
      knowledgeMessage, knowledgeError, selectedKnowledgeCategory, knowledgeRuleCount,
      knowledgePromptPreview, openKnowledgePage, loadKnowledge, saveKnowledgeDraft, publishKnowledge,
      discardKnowledgeDraft, addKnowledgeCategory, removeKnowledgeCategory, addKnowledgeRule,
      removeKnowledgeRule, moveKnowledgeRule,
    };
  },
}).mount("#app");
