import { ref, computed, onUnmounted } from "https://unpkg.com/vue@3/dist/vue.esm-browser.js";
import { FramePreview } from "./frame_preview.js";

export const QueryResources = {
  components: { FramePreview },
  props: { taskId: String, index: Number, resources: Array, hasTrace: Boolean },
  setup(props) {
    const group = ref(0), video = ref(null), trace = ref(null);
    const playing = ref(false), videoError = ref(false);
    const json = ref(null), message = ref(""), copyMessage = ref("");
    const current = computed(() => props.resources[group.value]);
    const grouped = computed(() => current.value.index != null);
    const base = computed(() => "/api/eval/" + encodeURIComponent(props.taskId)
      + "/items/" + props.index + "/export?format=");
    function url(format) {
      return base.value + format + (grouped.value && format !== "judge_calls"
        ? "&group_index=" + current.value.index : "");
    }
    function play() {
      videoError.value = false;
      playing.value = true;
      video.value.showModal();
    }
    let pending;
    function release() {
      pending?.abort();
      pending = null;
      json.value = null;
      copyMessage.value = "";
    }
    async function previewTrace() {
      release();
      message.value = "正在读取轨迹…";
      trace.value.showModal();
      const controller = new AbortController();
      pending = controller;
      try {
        const response = await fetch(url("judge_calls"), { cache: "no-store", signal: controller.signal });
        if (!response.ok) throw new Error("轨迹读取失败（HTTP " + response.status + "）");
        const body = await response.json();
        if (pending !== controller) return;
        json.value = body;
        message.value = "";
      } catch (error) {
        if (pending === controller) message.value = error.message;
      }
    }
    const pretty = value => JSON.stringify(value, null, 2);
    async function copyTrace() {
      try {
        await navigator.clipboard.writeText(pretty(json.value));
        copyMessage.value = "已复制";
      } catch { copyMessage.value = "浏览器不支持复制，请手动选择或下载"; }
    }
    onUnmounted(release);
    return { group, current, grouped, video, trace, playing, videoError, json, message,
      copyMessage, url, play, previewTrace, release, pretty, copyTrace };
  },
  template: `
    <div class="query-resources" aria-label="本题资源">
      <div v-if="current.answer_source">
        <strong>回答长图</strong>
        <a :href="url('answer_image')" target="_blank" rel="noopener">预览</a>
        <a :href="url('answer_download')">下载</a>
        <span class="hint">{{ current.answer_source }}</span>
      </div>
      <select v-if="grouped" v-model.number="group" aria-label="选择资源数据组">
        <option v-for="(resource,i) in resources" :key="i" :value="i">{{ resource.name }}</option>
      </select>
      <div>
        <strong>原视频</strong>
        <template v-if="current.has_video">
          <button @click="play" aria-label="预览原视频">预览</button>
          <a :href="url('video_download')" aria-label="下载原视频">下载</a>
        </template>
        <span v-else class="hint">暂无视频</span>
      </div>
      <div>
        <strong>抽帧结果<span v-if="current.frame_count"> · {{ current.frame_count }} 张</span></strong>
        <template v-if="current.frame_count">
          <frame-preview :task-id="taskId" :item-index="index" :selected-group="current.index"></frame-preview>
          <a :href="url('frames_zip')" aria-label="下载抽帧 ZIP">下载</a>
        </template>
        <span v-else class="hint">暂无抽帧</span>
      </div>
      <div>
        <strong>轨迹数据{{ grouped ? '（整题）' : '' }}</strong>
        <template v-if="hasTrace">
          <button @click="previewTrace" aria-label="预览轨迹 JSON">预览</button>
          <a :href="url('judge_calls')" aria-label="下载轨迹 JSON">下载</a>
        </template>
        <span v-else class="hint">暂无轨迹</span>
      </div>
    </div>
    <Teleport to="body">
      <dialog ref="video" class="frame-preview-dialog query-video" aria-label="原视频预览" @close="playing=false">
        <div class="frame-preview-head">
          <strong>原视频{{ grouped ? ' · '+current.name : '' }}</strong>
          <a :href="url('video_download')">下载原视频</a>
          <button @click="video.close()">关闭</button>
        </div>
        <video v-if="playing" :src="url('video_preview')" controls autoplay playsinline @error="videoError=true"></video>
        <p v-if="videoError" class="err">无法播放，请检查链接是否过期，或下载后使用本地播放器打开。</p>
      </dialog>
      <dialog ref="trace" class="frame-preview-dialog query-trace" aria-label="轨迹数据预览" @close="release">
        <div class="frame-preview-head">
          <strong>轨迹数据 · JSON</strong>
          <span role="status">{{ copyMessage }}</span>
          <button @click="copyTrace" :disabled="!json">复制全部</button>
          <a :href="url('judge_calls')">下载 JSON</a>
          <button @click="trace.close()">关闭</button>
        </div>
        <p v-if="message">{{ message }}</p>
        <div v-if="json" class="query-trace-content">
          <details v-for="(value,key) in json" :key="key" :open="key==='judge_calls'">
            <summary>{{ key }}{{ Array.isArray(value) ? ' ['+value.length+']' : '' }}</summary>
            <template v-if="key==='judge_calls'">
              <details v-for="(call,i) in value" :key="i" :open="i===value.length-1">
                <summary>#{{ i+1 }} · {{ call.ts }} · {{ call.model }} · {{ call.status }}</summary>
                <details v-for="(field,name) in call" :key="name">
                  <summary>{{ name }}</summary><pre>{{ pretty(field) }}</pre>
                </details>
              </details>
            </template>
            <pre v-else>{{ pretty(value) }}</pre>
          </details>
        </div>
      </dialog>
    </Teleport>
  `,
};
