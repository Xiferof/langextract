const SAMPLE_COMPLETE = `Service worker: Hello, support desk speaking. Which location or organisation are you calling from today?
Customer: Hi, this is Sunrise Care Home.
Service worker: Thanks. What room is having the issue, and what type of sensor is it?
Customer: It's room 102... oh sorry, I meant room 204. The bedsense unit there isn't sending alerts on time — notifications are delayed by about ten minutes.
Service worker: Got it, delayed notification on the bedsense in room 204. Do you happen to have the user ID for the resident?
Customer: Yes, the resident's user ID is U-4821.`;

const SAMPLE_INCOMPLETE = `Service worker: Support desk, how can I help?
Customer: Hi, calling from Oakwood Manor. We have a pendant where alerts aren't arriving at all.
Service worker: Okay, I'll log that notifications aren't arriving on the pendant. Let me check the rest of the details.`;

const HOTWORDS_STORAGE_KEY = "langextract_hotwords";
const IDENTIFIER_FIELD_IDS = new Set(["room", "sensor_id", "user_id"]);

const state = {
  config: null,
  evaluated: false,
  fieldValues: {}, // { [fieldId]: { value: string | null, evidence: string | null, edited: boolean } }
  cardRefs: {}, // { [fieldId]: { card, editedBadge, input, clearBtn, choiceStatus, choiceButtons, evidenceEl } }
  lastComputed: { status: "idle", api_payload: {}, required_found: 0, required_total: 0, missing_required: [] },
  recording: false,
  mediaRecorder: null,
  mediaStream: null,
  audioChunks: [],
  audioContext: null,
  analyser: null,
  meterRaf: null,
  timerInterval: null,
  recordStartedAt: 0,
  lastCopyAnnouncement: "",
};

const els = {
  healthPill: document.getElementById("health-pill"),
  healthText: document.getElementById("health-text"),
  modelSelect: document.getElementById("model-select"),
  sttModelSelect: document.getElementById("stt-model-select"),
  sttLanguageSelect: document.getElementById("stt-language-select"),
  hotwordsInput: document.getElementById("hotwords-input"),
  reloadConfigBtn: document.getElementById("reload-config-btn"),
  statusBanner: document.getElementById("status-banner"),
  statusIcon: document.getElementById("status-icon"),
  statusTitle: document.getElementById("status-title"),
  statusDetail: document.getElementById("status-detail"),
  statusCounter: document.getElementById("status-counter"),
  sttMeta: document.getElementById("stt-meta"),
  llmMeta: document.getElementById("llm-meta"),
  providerBadge: document.getElementById("provider-badge"),
  recordBtn: document.getElementById("record-btn"),
  recordBtnLabel: document.getElementById("record-btn-label"),
  audioUploadInput: document.getElementById("audio-upload-input"),
  resetBtn: document.getElementById("reset-btn"),
  micLevelBar: document.getElementById("mic-level-bar"),
  recordTimer: document.getElementById("record-timer"),
  sampleCompleteBtn: document.getElementById("sample-complete-btn"),
  sampleIncompleteBtn: document.getElementById("sample-incomplete-btn"),
  transcriptInput: document.getElementById("transcript-input"),
  extractTextBtn: document.getElementById("extract-text-btn"),
  fieldsGrid: document.getElementById("fields-grid"),
  jsonOutput: document.getElementById("json-output"),
  copyJsonBtn: document.getElementById("copy-json-btn"),
  copyTip: document.getElementById("copy-tip"),
  simulateApiBtn: document.getElementById("simulate-api-btn"),
  apiDialog: document.getElementById("api-preview-dialog"),
  dialogJsonPreview: document.getElementById("dialog-json-preview"),
};

function setStatus(kind, title, detail, counterText) {
  els.statusBanner.className = `status-banner status-${kind}`;
  const icons = {
    idle: "●",
    recording: "◉",
    processing: "◌",
    incomplete: "✕",
    complete: "✓",
  };
  els.statusIcon.textContent = icons[kind] || "●";
  els.statusTitle.textContent = title;
  els.statusDetail.textContent = detail;
  if (counterText !== undefined) {
    els.statusCounter.textContent = counterText;
  }
}

function initFieldValuesFromConfig() {
  state.evaluated = false;
  state.fieldValues = {};
  for (const field of state.config?.fields || []) {
    state.fieldValues[field.id] = { value: null, evidence: null, edited: false };
  }
}

function populateSelect(selectEl, options, preferredValue) {
  const previous = selectEl.value;
  selectEl.innerHTML = "";
  for (const optValue of options) {
    const opt = document.createElement("option");
    opt.value = optValue;
    opt.textContent = optValue;
    selectEl.appendChild(opt);
  }
  if (options.includes(previous)) {
    selectEl.value = previous;
  } else if (options.includes(preferredValue)) {
    selectEl.value = preferredValue;
  } else if (options.length > 0) {
    selectEl.value = options[0];
  }
}

function populateSTTControls(sttConfig) {
  const models = sttConfig.available_models?.length
    ? sttConfig.available_models
    : [sttConfig.model];
  populateSelect(els.sttModelSelect, models, sttConfig.model);

  const lang = sttConfig.language || "auto";
  if (["en", "auto", "nl"].includes(lang)) {
    els.sttLanguageSelect.value = lang;
  }
}

async function fetchConfig() {
  const res = await fetch("/api/config");
  if (!res.ok) throw new Error("Failed to load configuration");
  state.config = await res.json();

  els.providerBadge.textContent = `Provider: ${state.config.llm.provider}`;
  const llmModels = state.config.llm.available_models?.length
    ? state.config.llm.available_models
    : [state.config.llm.default_model];
  populateSelect(els.modelSelect, llmModels, state.config.llm.default_model);
  populateSTTControls(state.config.stt);

  initFieldValuesFromConfig();
  buildFieldCards();
  recomputeAndRenderState({ updateBanner: false });
  updateIdleBannerCounter();
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.status === "ok") {
      els.healthPill.className = "health-pill health-ok";
      els.healthText.textContent = `Ollama ready · STT: ${data.stt.active_model || data.stt.model}`;
    } else {
      els.healthPill.className = "health-pill health-error";
      els.healthText.textContent = `Ollama offline (${data.llm?.error || "unavailable"})`;
    }
  } catch {
    els.healthPill.className = "health-pill health-error";
    els.healthText.textContent = "Backend unreachable";
  }
}

function updateIdleBannerCounter() {
  const reqTotal = (state.config?.fields || []).filter((f) => f.required).length;
  els.statusCounter.textContent = `0 / ${reqTotal} required`;
}

function buildFieldCards() {
  els.fieldsGrid.innerHTML = "";
  state.cardRefs = {};

  for (const field of state.config?.fields || []) {
    const card = document.createElement("article");
    card.className = "field-card";

    const top = document.createElement("div");
    top.className = "field-card-top";

    const labelEl = document.createElement("label");
    labelEl.className = "field-label";
    labelEl.textContent = field.label;

    const badges = document.createElement("div");
    badges.className = "badges";

    const editedBadge = document.createElement("span");
    editedBadge.className = "tag tag-edited";
    editedBadge.textContent = "Edited";
    editedBadge.hidden = true;
    badges.appendChild(editedBadge);

    const reqTag = document.createElement("span");
    reqTag.className = `tag ${field.required ? "tag-required" : ""}`;
    reqTag.textContent = field.required ? "Required" : "Optional";
    badges.appendChild(reqTag);

    const typeTag = document.createElement("span");
    typeTag.className = "tag";
    typeTag.textContent = field.type;
    badges.appendChild(typeTag);

    top.append(labelEl, badges);

    const question = document.createElement("p");
    question.className = "field-question";
    question.textContent = field.question;

    card.append(top, question);

    const refs = {
      card,
      editedBadge,
      input: null,
      clearBtn: null,
      choiceStatus: null,
      choiceButtons: [],
      evidenceEl: null,
    };

    if (field.type === "choice" && Array.isArray(field.options)) {
      const choiceStatus = document.createElement("div");
      choiceStatus.className = "field-choice-status empty";
      choiceStatus.textContent = "Waiting for input…";
      refs.choiceStatus = choiceStatus;
      card.appendChild(choiceStatus);

      const pills = document.createElement("div");
      pills.className = "choice-pills";
      pills.setAttribute("role", "group");
      pills.setAttribute("aria-label", `${field.label} options`);

      for (const option of field.options) {
        const pillBtn = document.createElement("button");
        pillBtn.type = "button";
        pillBtn.className = "choice-pill";
        pillBtn.textContent = option;
        pillBtn.setAttribute("aria-pressed", "false");
        pillBtn.addEventListener("click", () => {
          const current = state.fieldValues[field.id]?.value ?? null;
          const nextValue = current === option ? null : option;
          state.evaluated = true;
          state.fieldValues[field.id] = {
            value: nextValue,
            evidence: null,
            edited: true,
          };
          recomputeAndRenderState({ updateBanner: true });
        });
        pills.appendChild(pillBtn);
        refs.choiceButtons.push({ option, button: pillBtn });
      }
      card.appendChild(pills);
    } else {
      const inputId = `field-input-${field.id}`;
      labelEl.setAttribute("for", inputId);

      const inputRow = document.createElement("div");
      inputRow.className = "field-input-row";

      const input = document.createElement("input");
      input.type = "text";
      input.id = inputId;
      input.name = field.id;
      input.className = "field-input";
      input.placeholder = field.required ? "Missing (required) — type to set" : "Optional — type to set";
      if (IDENTIFIER_FIELD_IDS.has(field.id)) {
        input.setAttribute("autocorrect", "off");
        input.setAttribute("autocapitalize", "none");
        input.setAttribute("spellcheck", "false");
      }

      if (Array.isArray(field.known_values) && field.known_values.length > 0) {
        const listId = `datalist-${field.id}`;
        const datalist = document.createElement("datalist");
        datalist.id = listId;
        for (const known of field.known_values) {
          const opt = document.createElement("option");
          opt.value = known;
          datalist.appendChild(opt);
        }
        input.setAttribute("list", listId);
        card.appendChild(datalist);
      }

      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "clear-field-btn";
      clearBtn.textContent = "×";
      clearBtn.setAttribute("aria-label", `Clear ${field.label}`);
      clearBtn.disabled = true;

      input.addEventListener("input", () => {
        const trimmed = input.value.trim();
        state.evaluated = true;
        state.fieldValues[field.id] = {
          value: trimmed ? trimmed : null,
          evidence: null,
          edited: true,
        };
        recomputeAndRenderState({ updateBanner: true, skipInputValueSyncFor: field.id });
      });

      clearBtn.addEventListener("click", () => {
        input.value = "";
        state.evaluated = true;
        state.fieldValues[field.id] = {
          value: null,
          evidence: null,
          edited: true,
        };
        recomputeAndRenderState({ updateBanner: true });
        input.focus();
      });

      inputRow.append(input, clearBtn);
      card.appendChild(inputRow);
      refs.input = input;
      refs.clearBtn = clearBtn;
    }

    const evidenceEl = document.createElement("div");
    evidenceEl.className = "field-evidence";
    evidenceEl.hidden = true;
    refs.evidenceEl = evidenceEl;
    card.appendChild(evidenceEl);

    state.cardRefs[field.id] = refs;
    els.fieldsGrid.appendChild(card);
  }
}

function recomputeAndRenderState({ updateBanner = true, skipInputValueSyncFor = null } = {}) {
  const fields = state.config?.fields || [];
  const apiPayload = {};
  const missingRequired = [];
  let requiredTotal = 0;

  for (const field of fields) {
    const entry = state.fieldValues[field.id] || { value: null, evidence: null, edited: false };
    const value = entry.value;
    const found = value !== null && value !== "";

    apiPayload[field.id] = found ? value : null;
    if (field.required) {
      requiredTotal += 1;
      if (!found) {
        missingRequired.push(field);
      }
    }

    const refs = state.cardRefs[field.id];
    if (!refs) continue;

    let cardClass = "field-card";
    if (found) {
      cardClass += " state-found";
    } else if (state.evaluated && field.required) {
      cardClass += " state-missing-required";
    }
    refs.card.className = cardClass;
    refs.editedBadge.hidden = !entry.edited;

    if (refs.input) {
      if (skipInputValueSyncFor !== field.id) {
        refs.input.value = found ? value : "";
      }
      refs.input.placeholder = state.evaluated
        ? field.required
          ? "Missing (required) — type to set"
          : "Not mentioned (optional)"
        : "Waiting for input…";
      refs.clearBtn.disabled = !found;
    }

    if (refs.choiceStatus) {
      refs.choiceStatus.className = `field-choice-status ${found ? "" : "empty"}`;
      refs.choiceStatus.textContent = found
        ? value
        : state.evaluated
          ? field.required
            ? "Missing (required) — select an option"
            : "Not mentioned (optional)"
          : "Waiting for input…";

      for (const item of refs.choiceButtons) {
        item.button.setAttribute("aria-pressed", String(value === item.option));
      }
    }

    if (entry.evidence) {
      refs.evidenceEl.textContent = `“${entry.evidence}”`;
      refs.evidenceEl.hidden = false;
    } else {
      refs.evidenceEl.textContent = "";
      refs.evidenceEl.hidden = true;
    }
  }

  const requiredFound = requiredTotal - missingRequired.length;
  const status = !state.evaluated
    ? "idle"
    : missingRequired.length === 0
      ? "complete"
      : "incomplete";

  state.lastComputed = {
    status,
    api_payload: apiPayload,
    required_found: requiredFound,
    required_total: requiredTotal,
    missing_required: missingRequired.map((f) => f.id),
  };

  els.jsonOutput.textContent = JSON.stringify(
    { status, data: apiPayload },
    null,
    2
  );
  els.simulateApiBtn.disabled = status !== "complete";

  if (updateBanner && state.evaluated) {
    const counter = `${requiredFound} / ${requiredTotal} required`;
    if (status === "complete") {
      setStatus(
        "complete",
        "Extraction Successful — All required information found",
        "Structured API payload is complete and ready to send.",
        counter
      );
    } else {
      const missingLabels = missingRequired.map((f) => f.label);
      setStatus(
        "incomplete",
        "Missing Required Information",
        `Still needed: ${missingLabels.join(", ")}`,
        counter
      );
    }
  }
}

function applyExtractionResult(extraction, transcription = null) {
  state.evaluated = true;
  for (const field of extraction.fields) {
    state.fieldValues[field.id] = {
      value: field.value,
      evidence: field.evidence,
      edited: false,
    };
  }

  if (transcription) {
    const langTag = transcription.language ? ` · ${transcription.language}` : "";
    const modelTag = transcription.model ? ` (${transcription.model}${langTag})` : "";
    els.sttMeta.textContent = `STT${modelTag}: ${transcription.stt_time_ms} ms`;
  }
  els.llmMeta.textContent = `LLM (${extraction.model}): ${extraction.extraction_time_ms} ms`;

  recomputeAndRenderState({ updateBanner: true });
}

function setBusy(isBusy) {
  els.extractTextBtn.disabled = isBusy;
  els.audioUploadInput.disabled = isBusy;
  els.recordBtn.disabled = isBusy && !state.recording;
}

async function runTranscriptExtraction(transcriptText) {
  const cleaned = transcriptText.trim();
  if (!cleaned) {
    setStatus("incomplete", "Transcript is empty", "Record audio or enter a transcript first.");
    return;
  }

  setBusy(true);
  setStatus(
    "processing",
    "Extracting structured fields…",
    `Running ${els.modelSelect.value} against your question schema.`
  );

  try {
    const res = await fetch("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transcript: cleaned,
        model: els.modelSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Extraction failed");
    }
    applyExtractionResult(data);
  } catch (err) {
    setStatus("incomplete", "Extraction error", err.message || String(err));
  } finally {
    setBusy(false);
  }
}

async function processAudioBlob(blob, filename = "recording.webm") {
  setBusy(true);
  const sttModel = els.sttModelSelect.value;
  const sttLanguage = els.sttLanguageSelect.value;
  const hotwords = els.hotwordsInput.value.trim();

  setStatus(
    "processing",
    "Transcribing speech & extracting fields…",
    `Running faster-whisper (${sttModel}, ${sttLanguage}) followed by ${els.modelSelect.value}.`
  );

  try {
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("model", els.modelSelect.value);
    form.append("stt_model", sttModel);
    form.append("language", sttLanguage);
    if (hotwords) {
      form.append("hotwords", hotwords);
    }

    const res = await fetch("/api/process-audio", {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Audio processing failed");
    }

    els.transcriptInput.value = data.transcription.transcript;
    applyExtractionResult(data.extraction, data.transcription);
    fetchHealth();
  } catch (err) {
    setStatus("incomplete", "Audio processing error", err.message || String(err));
  } finally {
    setBusy(false);
  }
}

function pickRecorderMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

function formatDuration(ms) {
  const totalSeconds = Math.floor(ms / 1000);
  const mins = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
  const secs = String(totalSeconds % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function startMicMeter(stream) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  state.audioContext = new AudioCtx();
  const source = state.audioContext.createMediaStreamSource(stream);
  state.analyser = state.audioContext.createAnalyser();
  state.analyser.fftSize = 256;
  source.connect(state.analyser);

  const dataArray = new Uint8Array(state.analyser.frequencyBinCount);
  const update = () => {
    if (!state.recording || !state.analyser) return;
    state.analyser.getByteTimeDomainData(dataArray);
    let peak = 0;
    for (let i = 0; i < dataArray.length; i++) {
      const dev = Math.abs(dataArray[i] - 128) / 128;
      if (dev > peak) peak = dev;
    }
    const pct = Math.min(100, Math.round(peak * 180));
    els.micLevelBar.style.width = `${pct}%`;
    state.meterRaf = requestAnimationFrame(update);
  };
  update();
}

function stopMediaResources() {
  if (state.meterRaf) cancelAnimationFrame(state.meterRaf);
  state.meterRaf = null;
  if (state.timerInterval) clearInterval(state.timerInterval);
  state.timerInterval = null;
  els.micLevelBar.style.width = "0%";

  if (state.audioContext) {
    state.audioContext.close().catch(() => {});
    state.audioContext = null;
  }
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
    state.mediaStream = null;
  }
}

async function toggleRecording() {
  if (state.recording) {
    state.recording = false;
    els.recordBtn.classList.remove("is-recording");
    els.recordBtnLabel.textContent = "Start Recording";
    state.mediaRecorder?.stop();
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("incomplete", "Microphone unavailable", "Browser microphone access requires localhost or HTTPS.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.mediaStream = stream;
    state.audioChunks = [];

    const mimeType = pickRecorderMimeType();
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    state.mediaRecorder = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        state.audioChunks.push(event.data);
      }
    };

    recorder.onstop = async () => {
      stopMediaResources();
      const finalMime = recorder.mimeType || "audio/webm";
      const ext = finalMime.includes("ogg") ? "ogg" : "webm";
      const blob = new Blob(state.audioChunks, { type: finalMime });
      await processAudioBlob(blob, `mic-recording.${ext}`);
    };

    state.recording = true;
    state.recordStartedAt = Date.now();
    els.recordTimer.textContent = "00:00";
    els.recordBtn.classList.add("is-recording");
    els.recordBtnLabel.textContent = "Stop & Extract";
    setStatus(
      "recording",
      "Listening to microphone…",
      "Speak the call details, then click 'Stop & Extract' to run single-pass extraction."
    );

    startMicMeter(stream);
    state.timerInterval = setInterval(() => {
      els.recordTimer.textContent = formatDuration(Date.now() - state.recordStartedAt);
    }, 250);

    recorder.start(250);
  } catch (err) {
    stopMediaResources();
    setStatus("incomplete", "Microphone access denied", err.message || String(err));
  }
}

let copyTimer = null;
async function copyJsonPayload() {
  const text = els.jsonOutput.textContent.trim();
  if (!text) return;

  let ok = false;
  try {
    await navigator.clipboard.writeText(text);
    ok = true;
  } catch {
    ok = false;
  }

  clearTimeout(copyTimer);
  els.copyJsonBtn.removeAttribute("data-copied");
  els.copyJsonBtn.removeAttribute("data-failed");
  els.copyTip.textContent = "";

  let message = ok ? "Copied" : "Copy failed";
  if (message === state.lastCopyAnnouncement) {
    message += "\u00A0";
  }
  state.lastCopyAnnouncement = message;

  void els.copyJsonBtn.offsetWidth;
  els.copyJsonBtn.setAttribute(ok ? "data-copied" : "data-failed", "");
  requestAnimationFrame(() => {
    els.copyTip.textContent = message;
  });

  copyTimer = setTimeout(() => {
    els.copyJsonBtn.removeAttribute("data-copied");
    els.copyJsonBtn.removeAttribute("data-failed");
    els.copyTip.textContent = "";
  }, 2000);
}

function setupDialogFallback() {
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    els.apiDialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, els.apiDialog);
    });
    els.apiDialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, els.apiDialog)) {
        els.apiDialog.close();
      }
    });
  }
  els.apiDialog.addEventListener("close", () => {
    els.apiDialog.returnValue = "";
  });
}

function resetAll() {
  if (state.recording) {
    state.recording = false;
    els.recordBtn.classList.remove("is-recording");
    els.recordBtnLabel.textContent = "Start Recording";
    state.mediaRecorder?.stop();
  }
  els.transcriptInput.value = "";
  els.recordTimer.textContent = "00:00";
  els.sttMeta.textContent = "STT: —";
  els.llmMeta.textContent = "LLM: —";
  initFieldValuesFromConfig();
  recomputeAndRenderState({ updateBanner: false });
  updateIdleBannerCounter();
  setStatus(
    "idle",
    "Ready to record or analyze a call",
    "Speak into your microphone, upload an audio file, or load a sample conversation to extract structured API data."
  );
}

function restoreHotwords() {
  try {
    const saved = localStorage.getItem(HOTWORDS_STORAGE_KEY);
    if (saved) {
      els.hotwordsInput.value = saved;
    }
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
  els.hotwordsInput.addEventListener("input", () => {
    try {
      localStorage.setItem(HOTWORDS_STORAGE_KEY, els.hotwordsInput.value);
    } catch {
      // Ignore storage access errors.
    }
  });
}

function wireEvents() {
  els.recordBtn.addEventListener("click", toggleRecording);

  els.audioUploadInput.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    await processAudioBlob(file, file.name);
  });

  els.extractTextBtn.addEventListener("click", () => {
    runTranscriptExtraction(els.transcriptInput.value);
  });

  els.sampleCompleteBtn.addEventListener("click", () => {
    els.transcriptInput.value = SAMPLE_COMPLETE;
    runTranscriptExtraction(SAMPLE_COMPLETE);
  });

  els.sampleIncompleteBtn.addEventListener("click", () => {
    els.transcriptInput.value = SAMPLE_INCOMPLETE;
    runTranscriptExtraction(SAMPLE_INCOMPLETE);
  });

  els.resetBtn.addEventListener("click", resetAll);

  els.reloadConfigBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/config/reload", { method: "POST" });
      if (!res.ok) throw new Error("Failed to reload schema");
      state.config = await res.json();
      const llmModels = state.config.llm.available_models?.length
        ? state.config.llm.available_models
        : [state.config.llm.default_model];
      populateSelect(els.modelSelect, llmModels, state.config.llm.default_model);
      populateSTTControls(state.config.stt);
      initFieldValuesFromConfig();
      buildFieldCards();
      recomputeAndRenderState({ updateBanner: false });
      updateIdleBannerCounter();
      setStatus("idle", "Schema reloaded", "Updated fields loaded from config/questions.yaml.");
    } catch (err) {
      setStatus("incomplete", "Reload failed", err.message || String(err));
    }
  });

  els.copyJsonBtn.addEventListener("click", copyJsonPayload);

  els.simulateApiBtn.addEventListener("click", () => {
    if (state.lastComputed.status !== "complete") return;
    els.dialogJsonPreview.textContent = JSON.stringify(
      {
        status: state.lastComputed.status,
        data: state.lastComputed.api_payload,
      },
      null,
      2
    );
    els.apiDialog.showModal();
  });

  setupDialogFallback();
}

async function init() {
  restoreHotwords();
  wireEvents();
  await fetchConfig();
  await fetchHealth();
}

init();
