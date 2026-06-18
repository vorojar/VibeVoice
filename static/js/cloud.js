// ===== 60db 云端提供商 =====
// 声音列表加载 + 语音转文字（STT）

let cloudVoicesLoaded = false;

// 读取当前云端配置（语速/稳定性/相似度/声音）
function getCloudConfig() {
  return {
    voice_id: document.getElementById("cloud-voice")?.value || "",
    speed: parseFloat(document.getElementById("cloud-speed")?.value || "1"),
    stability: parseFloat(document.getElementById("cloud-stability")?.value || "50"),
    similarity: parseFloat(document.getElementById("cloud-similarity")?.value || "75"),
  };
}

// 加载 60db 声音列表，填充下拉框
async function loadCloudVoices() {
  const select = document.getElementById("cloud-voice");
  const statusEl = document.getElementById("cloud-status");
  if (!select) return;

  select.innerHTML = `<option value="">${t("config.cloudVoiceLoading")}</option>`;

  try {
    // 先检查提供商是否配置了 API key
    const provRes = await fetch("/cloud/providers");
    const provData = await provRes.json();
    const sixtydb = (provData.providers || []).find((p) => p.id === CLOUD_PROVIDER);
    if (sixtydb && !sixtydb.configured) {
      select.innerHTML = `<option value="">—</option>`;
      if (statusEl) statusEl.innerHTML = `<span class="text-red-600">${t("cloud.notConfigured")}</span>`;
      cloudVoices = [];
      return;
    }

    const res = await fetch(`/cloud/${CLOUD_PROVIDER}/voices`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    cloudVoices = data.voices || [];

    if (cloudVoices.length === 0) {
      select.innerHTML = `<option value="">${t("cloud.noVoices")}</option>`;
      if (statusEl) statusEl.textContent = "";
      cloudVoicesLoaded = true;
      return;
    }

    select.innerHTML = cloudVoices
      .map((v) => {
        const tags = [v.language, v.gender, v.accent].filter(Boolean).join(" · ");
        const label = tags ? `${v.name} (${tags})` : v.name;
        return `<option value="${v.voice_id}">${label}</option>`;
      })
      .join("");

    // 恢复上次选择
    if (selectedCloudVoiceId) select.value = selectedCloudVoiceId;
    selectedCloudVoiceId = select.value;
    if (statusEl) statusEl.textContent = "";
    cloudVoicesLoaded = true;
  } catch (error) {
    select.innerHTML = `<option value="">—</option>`;
    if (statusEl) statusEl.innerHTML = `<span class="text-red-600">${error.message}</span>`;
    cloudVoices = [];
  }
}

// 进入 60db tab 时按需加载一次
function ensureCloudVoicesLoaded() {
  if (!cloudVoicesLoaded) loadCloudVoices();
}

// 语音转文字：上传音频 → 转写填入文本框
async function transcribeAudio(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  const statusEl = document.getElementById("stt-status");
  if (statusEl) statusEl.innerHTML = `<span class="spinner" style="width:12px;height:12px;border-width:2px"></span> ${t("stt.transcribing")}`;

  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("provider", CLOUD_PROVIDER);
    formData.append("language", "auto");

    const res = await fetch("/stt", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    const text = data.text || "";

    const textInput = document.getElementById("text-input");
    if (textInput) {
      textInput.value = text;
      updateCharCount();
    }
    if (statusEl) {
      statusEl.innerHTML = `<span class="text-green-600">${t("stt.done")} (${text.length} ${t("stats.chars")})</span>`;
    }
  } catch (error) {
    if (statusEl) statusEl.innerHTML = `<span class="text-red-600">${t("stt.failed")}: ${error.message}</span>`;
  } finally {
    input.value = ""; // 允许重复上传同一文件
  }
}
