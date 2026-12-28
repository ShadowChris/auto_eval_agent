import { ref, computed, watch, onUnmounted } from "https://unpkg.com/vue@3/dist/vue.esm-browser.js";
import { QueryResources } from "./query_resources.js";

export const QueryDetail = {
  components: { QueryResources },
  props: { taskId: String, row: Object, position: Number, total: Number, tab: Number },
  emits: ["move", "collapse", "update:tab"],
  setup(props) {
    const viewer = ref(null);
    const data = ref(null), error = ref("");
    const selected = ref(0), image = ref(0), notice = ref("");
    const call = computed(() => data.value?.calls[selected.value]);
    const media = computed(() => call.value?.media || []);
    const result = computed(() => call.value?.correctness ? call.value : selected.value ? {} : props.row || {});
    const text = value => typeof value === "object" && value !== null ? JSON.stringify(value, null, 2) : String(value ?? "");
    let pending;
    function clear() {
      pending?.abort();
      pending = null;
      data.value = null;
    }
    async function load() {
      clear();
      selected.value = 0;
      error.value = notice.value = "";
      const controller = new AbortController();
      pending = controller;
      try {
        const response = await fetch("/api/eval/" + encodeURIComponent(props.taskId) + "/items/" + props.row.index + "/export?format=detail",
          { signal: controller.signal, cache: "no-store" });
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || "详情读取失败");
        if (pending === controller) data.value = body;
      } catch (e) {
        if (pending === controller) error.value = e.message;
      }
    }
    function preview(n) {
      image.value = (n + media.value.length) % media.value.length;
      if (!viewer.value.open) viewer.value.showModal();
    }
    async function copy(value) {
      try {
        await navigator.clipboard.writeText(text(value));
        notice.value = "已复制";
      } catch { notice.value = "浏览器不支持复制，请选中文本手动复制"; }
    }
    watch([() => props.taskId, () => props.row.index, () => props.row.finished_at], load, { immediate: true });
    watch([selected, () => props.tab], () => { notice.value = ""; });
    onUnmounted(clear);
    return { viewer, data, error, selected, image, notice,
      call, media, result, text, copy, preview,
      tabs: ["基本信息", "模型输入", "模型输出", "评估结果"],
      fields: { correctness:"完成判定", total:"总分", rationale:"判定理由", issue_types:"问题类型",
        need_review_cate:"需复核类别", is_low_level:"是否低级", rubric:"维度分数", rubric_reasons:"评分理由",
        personalization_overall:"个性化综合评估", local_source_citation:"有据可依", personalization:"个性化评分",
        cards:"挂卡", error:"错误信息", group_results:"分组结果" } };
  },
  template: `
      <div class="query-detail" role="region" aria-label="评估详情">
          <header>
            <div class="row">
              <strong>评估详情 · {{ row.item_id || row.case_id }}</strong>
              <span class="hint">{{ position + 1 }} / {{ total }}</span>
              <button :disabled="position <= 0" @click="$emit('move',position-1)">上一题</button>
              <button :disabled="position >= total-1" @click="$emit('move',position+1)">下一题</button>
              <button @click="$emit('collapse')">收起</button>
            </div>
            <h3>{{ row.query }}</h3>
            <query-resources v-if="data?.resources?.length" :task-id="taskId" :index="Number(row.index)"
              :resources="data.resources" :has-trace="!!data.calls.length"></query-resources>
            <select v-if="data?.calls.length" v-model="selected" aria-label="选择模型调用">
              <option v-for="(entry,i) in data.calls" :key="i" :value="i">
                {{ i===0 ? '最新 · ' : '' }}· {{ entry.ts }} · {{ entry.judge }} · {{ entry.model }}
              </option>
            </select>
            <nav class="row"><button v-for="(label,i) in tabs" :class="{primary:i===tab}" @click="$emit('update:tab',i)">{{ label }}</button>
              <span class="hint" role="status">{{ notice }}</span>
            </nav>
          </header>
          <div class="query-detail-body" :key="[row.index,selected,tab].join(':')">
            <p v-if="error" class="err">{{ error }}</p>
            <p v-else-if="!data" class="hint">正在读取本题调用记录…</p>
            <p v-else-if="!call" class="hint">暂无调用轨迹，仅显示已有的题目和评估结果。</p>
            <template v-if="tab===0">
              <p>{{ call?.provider_name || row.judge_provider }} · {{ call?.model || row.judge_model }} · {{ call?.latency_s ?? result.latency_s ?? '—' }} 秒</p>
              <p>评估标准：{{ call?.standard_version || row.standard_version || '—' }}　抽帧版本：{{ call?.keyframe_version || row.keyframe_version || '—' }}</p>
              <p v-if="call?.request_id" class="hint">请求 ID：{{ call.request_id }}</p>
              <template v-for="group in data?.resources || []">
                <p v-for="file in group.profile_files || []" class="hint">
                  {{ group.name }} · 预制附件 {{ file.index }}：{{ file.name || '未识别' }}（{{ file.type || '未知格式' }}）· {{ file.status }}
                  <span v-if="file.chars"> · {{ file.chars }} 字符</span><span v-if="file.tiles"> · {{ file.tiles }} 张图</span>
                  <span v-if="file.status==='成功'"> · 解析内容见 Prompt</span>
                </p>
              </template>
              <template v-for="(value,label) in {'背景':data?.inputs.context || row.context,'预期结果':data?.inputs.expected_result,'用户预制信息':data?.inputs.user_profile_snapshot,'用户预制附件':data?.inputs.user_profile_snapshot_attachments,'Agent 自述':call?.answer || data?.inputs.answer || row.answer,'错误信息':row.error}">
                <template v-if="value"><h4>{{ label }}</h4><pre>{{ text(value) }}</pre></template>
              </template>
            </template>
            <template v-if="tab===1 && call">
              <details v-for="(value,label) in {'System Prompt':call.system,'User Prompt':call.user,'完整消息序列（图片以引用表示）':call.messages}" :open="label==='User Prompt'">
                <summary>{{ label }} · {{ text(value).length }} 字符</summary>
                <button @click="copy(value)">复制</button><pre>{{ text(value) || '未记录' }}</pre>
              </details>
              <h4>用户图片、预制图、回答截图与关键帧 · {{ media.length }} 张</h4>
              <div class="detail-media">
                <button v-for="(m,i) in media" :key="i" :disabled="!m.url" @click="preview(i)">
                  <img v-if="m.url" loading="lazy" :src="m.url" alt="图片不可用">
                  {{ i+1 }} · {{ m.label }}{{ m.url ? '' : '（不可用）' }}
                </button>
              </div>
            </template>
            <template v-if="tab===2 && call">
              <p>调用状态：{{ call.status || '—' }}</p>
              <pre v-if="call.error">{{ text(call.error) }}</pre>
              <button v-if="call.model_raw_output" @click="copy(call.model_raw_output)">复制原始输出</button>
              <pre>{{ text(call.model_raw_output) || '未单独记录最终输出，请查看下方调用轮次' }}</pre>
              <details v-for="(r,i) in call.rounds"><summary>第 {{ i+1 }} 次响应 · {{ r.finish_reason || '—' }}</summary><pre>{{ text(r) }}</pre></details>
            </template>
            <template v-if="tab===3">
              <p v-if="!result.correctness && !result.error && !result.group_results">本次调用未记录独立评估结果。</p>
              <template v-for="(label,key) in fields"><template v-if="result[key]!=null">
                <h4>{{ label }}</h4><pre>{{ text(result[key]) }}</pre>
              </template></template>
            </template>
          </div>
      </div>
    <Teleport to="body">
      <dialog ref="viewer" class="detail-viewer" aria-label="模型输入图片" @keydown.left.prevent="preview(image-1)" @keydown.right.prevent="preview(image+1)">
        <template v-if="media.length">
          <div class="row"><button @click="preview(image-1)">上一张</button>
            {{ image+1 }} / {{ media.length }} · {{ media[image]?.label }}
            <button @click="preview(image+1)">下一张</button><button @click="viewer.close()">关闭</button></div>
          <img v-if="media[image]?.url" :src="media[image].url" alt="图片不可用"><p v-else>该图片已不可用</p>
        </template>
      </dialog>
    </Teleport>
  `,
};
